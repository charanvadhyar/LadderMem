"""Run one memory system over a set of episodes and log every question.

For each episode: reset memory, write every turn in order, forget to the storage budget, then
answer each question from retrieved context with the shared reader prompt.

Built for sessions that die without warning (Colab):
- every answer is appended to predictions.jsonl and flushed to disk as soon as it exists;
- on restart (resume=True, the default) questions already in that file are skipped, and an episode
  whose questions are all done is not rebuilt at all;
- for systems with an expensive write phase (cacheable=True), the built memory is saved per episode
  under cache_dir before forgetting, so restarts and other budgets reuse it with no LLM calls.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from tqdm import tqdm

from ..data.schema import Episode, Question
from ..llm.client import ChatClient
from ..memory.base import Memory, Passage
from ..tokens import count_tokens
from . import metrics
from .judge import judge as judge_answer

READER_PROMPT = """Below are excerpts from past conversations, with dates.

{context}

Answer the question using only the excerpts. Give a short answer (a few words or one sentence).
If the excerpts do not contain the answer, reply "Not mentioned".
{when}Question: {question}
Answer:"""


def answer(reader: ChatClient, q: Question, passages: list[Passage]) -> tuple[str, str]:
    context = "\n\n".join(p.text for p in passages) or "(no excerpts)"
    when = f"Today's date: {q.asked_at:%Y-%m-%d}.\n" if q.asked_at else ""
    pred = reader.chat([{"role": "user", "content": READER_PROMPT.format(context=context, when=when,
                                                                         question=q.question)}])
    return pred, context


def score(q: Question, pred: str, judge_client: ChatClient | None) -> dict:
    out = {}
    if q.unanswerable:
        ok = metrics.says_unanswerable(pred)
        out.update(f1=float(ok), bleu1=float(ok), em=float(ok))
    else:
        out.update(f1=metrics.f1(pred, q.answer), bleu1=metrics.bleu1(pred, q.answer),
                   em=metrics.exact_match(pred, q.answer))
    if judge_client is not None:
        out["judge"] = float(judge_answer(judge_client, q, pred))
    return out


def load_done(log_path: Path) -> list[dict]:
    """Rows already written by an earlier session. A last line cut off mid-write is dropped."""
    rows = []
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def _build(memory: Memory, ep: Episode, cache_dir: Path | None) -> str:
    """Write the episode into memory, from the cache when possible. Returns 'cache' or 'built'."""
    memory.reset()
    cache = cache_dir / memory.name / f"{ep.episode_id}.pkl" if (cache_dir and memory.cacheable) else None
    if cache is not None and memory.load(cache):
        return "cache"
    for turn in ep.turns:
        memory.write(turn)
    if cache is not None:
        memory.save(cache)
    return "built"


def run(memory: Memory, episodes: list[Episode], reader: ChatClient, out_dir: str | Path,
        budget_frac: float = 1.0, read_budget: int = 2000, judge_client: ChatClient | None = None,
        tokenizer: str | None = None, resume: bool = True, cache_dir: str | Path | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir) if cache_dir else None
    log_path = out_dir / "predictions.jsonl"
    rows = load_done(log_path) if resume else []
    done = {(r["episode"], r["question_id"]) for r in rows}
    # rewrite the file from the clean rows, so a cut-off last line never sits in the middle
    with log_path.open("w", encoding="utf-8") as log:
        for r in rows:
            log.write(json.dumps(r, default=str) + "\n")
    t0 = time.time()
    builds = {"cache": 0, "built": 0, "skipped": 0}
    with log_path.open("a", encoding="utf-8") as log:
        for ep in tqdm(episodes, desc=memory.name):
            todo = [q for q in ep.questions if (ep.episode_id, q.question_id) not in done]
            if not todo:
                builds["skipped"] += 1
                continue
            builds[_build(memory, ep, cache_dir)] += 1
            full_tokens = memory.stored_tokens()
            if budget_frac < 1.0:
                memory.forget(int(full_tokens * budget_frac))
            stored = memory.stored_tokens()
            for q in todo:
                passages = memory.retrieve(q, read_budget)
                pred, context = answer(reader, q, passages)
                row = {"episode": ep.episode_id, "question_id": q.question_id, "qtype": q.qtype,
                       "question": q.question, "gold": q.answer, "pred": pred,
                       "unanswerable": q.unanswerable, "stored_tokens": stored, "full_tokens": full_tokens,
                       "read_tokens": count_tokens(context, tokenizer),
                       "retrieved_ids": [i for p in passages for i in p.source_ids],
                       "evidence": q.evidence, **score(q, pred, judge_client)}
                rows.append(row)
                log.write(json.dumps(row, default=str) + "\n")
                log.flush()
                os.fsync(log.fileno())
    summary = summarize(rows)
    summary.update(system=memory.name, budget_frac=budget_frac, read_budget=read_budget,
                   episodes=len(episodes), complete=len(rows) == sum(len(e.questions) for e in episodes),
                   builds=builds, seconds_this_session=round(time.time() - t0, 1),
                   reader_usage_this_session=reader.usage(),
                   judge_usage_this_session=judge_client.usage() if judge_client else None)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def summarize(rows: list[dict]) -> dict:
    def agg(rs):
        d = {"n": len(rs)}
        for k in ("f1", "bleu1", "em", "judge"):
            vals = [r[k] for r in rs if k in r]
            if vals:
                d[k] = round(mean(vals), 4)
        return d
    by_type = {}
    for r in rows:
        by_type.setdefault(r["qtype"], []).append(r)
    answerable = [r for r in rows if not r["unanswerable"]]
    return {"overall": agg(rows), "answerable_only": agg(answerable),
            "by_type": {k: agg(v) for k, v in sorted(by_type.items())},
            "mean_stored_tokens": round(mean(r["stored_tokens"] for r in rows), 1) if rows else 0,
            "mean_read_tokens": round(mean(r["read_tokens"] for r in rows), 1) if rows else 0,
            "evidence_recall": round(mean(
                len(set(r["evidence"]) & set(r["retrieved_ids"])) / len(r["evidence"])
                for r in rows if r["evidence"]), 4) if any(r["evidence"] for r in rows) else None}
