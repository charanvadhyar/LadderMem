"""Run one memory system over a set of episodes and log every question.

For each episode: reset memory, write every turn in order, forget to the storage budget, then
answer each question from retrieved context with the shared reader prompt.
"""

from __future__ import annotations

import json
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


def run(memory: Memory, episodes: list[Episode], reader: ChatClient, out_dir: str | Path,
        budget_frac: float = 1.0, read_budget: int = 2000, judge_client: ChatClient | None = None,
        tokenizer: str | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "predictions.jsonl"
    rows = []
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        for ep in tqdm(episodes, desc=memory.name):
            memory.reset()
            for turn in ep.turns:
                memory.write(turn)
            full_tokens = memory.stored_tokens()
            budget = int(full_tokens * budget_frac)
            if budget_frac < 1.0:
                memory.forget(budget)
            stored = memory.stored_tokens()
            for q in ep.questions:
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
    summary = summarize(rows)
    summary.update(system=memory.name, budget_frac=budget_frac, read_budget=read_budget,
                   episodes=len(episodes), seconds=round(time.time() - t0, 1), reader_usage=reader.usage())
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
