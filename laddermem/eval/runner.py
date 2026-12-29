"""Run one memory system over a set of episodes and log every question.

For each episode: reset memory, write every turn in order, forget to the storage budget, then
answer each question from retrieved context with the shared reader prompt.

Built for sessions that die without warning (Colab):
- every answer is appended to predictions.jsonl and flushed to disk as soon as it exists;
- on restart (resume=True, the default) questions already in that file are skipped, and an episode
  whose questions are all done is not rebuilt at all;
- for systems with an expensive write phase (cacheable=True), the built memory is saved per episode
  under cache_dir before forgetting, so restarts and other budgets reuse it with no LLM calls.

With concurrency > 1, episodes and the questions inside each run on threads, each episode with
its own memory instance; the LLM clients cap requests in flight, and vLLM batches them.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from tqdm import tqdm

from ..data.schema import Episode, Question
from ..llm.client import ChatClient
from ..memory.base import Memory, Passage
from ..tokens import count_tokens, say_date
from . import metrics
from .judge import judge as judge_answer

READER_PROMPT = """Below are excerpts from past conversations, with dates.

{context}

Answer the question using only the excerpts. Reply with the answer only, in a few words: no
explanation, no working.
The date in brackets is when that excerpt was said. Work out relative times from it: "yesterday"
said on 8 May 2023 means 7 May 2023, "last year" said in 2023 means 2022. Write dates like
"7 May 2023".
If the excerpts do not contain the answer, reply "Not mentioned".
{note}{when}Question: {question}
Answer:"""


def answer(reader: ChatClient, q: Question, passages: list[Passage]) -> tuple[str, str]:
    context = "\n\n".join(p.text for p in passages) or "(no excerpts)"
    when = f"Today's date: {say_date(q.asked_at)}.\n" if q.asked_at else ""
    note = f"{q.reader_note}\n" if q.reader_note else ""
    pred = reader.chat([{"role": "user", "content": READER_PROMPT.format(context=context, when=when, note=note,
                                                                         question=q.question)}])
    return pred, context


def score(q: Question, pred: str, judge_client: ChatClient | None) -> dict:
    out = {}
    if q.unanswerable:
        ok = metrics.says_unanswerable(pred)
        out.update(f1=float(ok), bleu1=float(ok), em=float(ok))
    else:
        golds = [q.answer] + [a for a in q.alt_answers if a]
        out.update(f1=max(metrics.f1(pred, g) for g in golds), bleu1=metrics.bleu1(pred, q.answer),
                   em=metrics.exact_match(pred, q.answer),
                   sub_em=float(any(metrics.normalize(g) and metrics.normalize(g) in metrics.normalize(pred)
                                    for g in golds)))
    if judge_client is not None:
        out["judge"] = float(judge_answer(judge_client, q, pred))
    return out


_HIST: dict = {}


def history_size(ep: Episode, tokenizer: str | None) -> int:
    key = (ep.episode_id, tokenizer)
    if key not in _HIST:
        _HIST[key] = sum(count_tokens(f"{t.speaker}: {t.text}", tokenizer) for t in ep.turns)
    return _HIST[key]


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
    cache = cache_dir / memory.build_tag / f"{ep.episode_id}.pkl" if (cache_dir and memory.cacheable) else None
    if cache is not None and memory.load(cache):
        memory.prepare()
        return "cache"
    for turn in ep.turns:
        memory.write(turn)
    memory.finish()
    if cache is not None:
        memory.save(cache)        # the canonical build, before any variant changes it
    memory.prepare()
    return "built"


def run(memory: Memory, episodes: list[Episode], reader: ChatClient, out_dir: str | Path,
        budget_frac: float = 1.0, read_budget: int = 2000, judge_client: ChatClient | None = None,
        tokenizer: str | None = None, resume: bool = True, cache_dir: str | Path | None = None,
        concurrency: int = 1, episode_concurrency: int | None = None) -> dict:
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
    forget_stats: list[dict] = []
    lock = threading.Lock()
    work = [(ep, [q for q in ep.questions if (ep.episode_id, q.question_id) not in done]) for ep in episodes]
    builds["skipped"] = sum(1 for _, todo in work if not todo)
    work = [w for w in work if w[1]]
    bar = tqdm(total=sum(len(t) for _, t in work), desc=memory.name)

    with log_path.open("a", encoding="utf-8") as log:
        def ask(mem: Memory, ep: Episode, q: Question, stored: int, full_tokens: int,
                history_tokens: int, budget_tokens: int) -> None:
            passages = mem.retrieve(q, read_budget)
            pred, context = answer(reader, q, passages)
            row = {"episode": ep.episode_id, "question_id": q.question_id, "qtype": q.qtype,
                   "question": q.question, "gold": q.answer, "pred": pred,
                   "unanswerable": q.unanswerable, "stored_tokens": stored, "full_tokens": full_tokens,
                   "history_tokens": history_tokens, "budget_tokens": budget_tokens if budget_frac < 1.0 else None,
                   "read_tokens": count_tokens(context, tokenizer),
                   "retrieved_ids": [i for p in passages for i in p.source_ids],
                   "evidence": q.evidence, **score(q, pred, judge_client)}
            line = json.dumps(row, default=str) + "\n"
            with lock:
                rows.append(row)
                log.write(line)
                log.flush()
                os.fsync(log.fileno())
                bar.update(1)

        failed: list[dict] = []

        def episode(ep: Episode, todo: list[Question]) -> None:
            try:
                _episode(ep, todo)
            except Exception as e:                      # one bad history must not stop the run
                with lock:
                    failed.append({"episode": ep.episode_id, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                    bar.write(f"episode {ep.episode_id} failed: {type(e).__name__}: {str(e)[:200]}")

        def _episode(ep: Episode, todo: list[Question]) -> None:
            mem = memory if (concurrency == 1 or (episode_concurrency or concurrency) == 1) else memory.fresh()
            how = _build(mem, ep, cache_dir)
            full_tokens = mem.stored_tokens()
            # The budget is a fraction of the history's own tokens (speaker and text of every turn),
            # counted once with the budget tokenizer, so every system gets the same number of tokens.
            history_tokens = history_size(ep, tokenizer)
            budget_tokens = int(history_tokens * budget_frac)
            fs = mem.forget(budget_tokens) if budget_frac < 1.0 else None
            stored = mem.stored_tokens()
            with lock:
                builds[how] += 1
                if fs:
                    forget_stats.append(fs)
            if concurrency == 1 or len(todo) == 1:
                for q in todo:
                    ask(mem, ep, q, stored, full_tokens, history_tokens, budget_tokens)
            else:
                with ThreadPoolExecutor(max_workers=min(concurrency, len(todo))) as pool:
                    list(pool.map(lambda q: ask(mem, ep, q, stored, full_tokens, history_tokens, budget_tokens), todo))

        if concurrency == 1:
            for ep, todo in work:
                episode(ep, todo)
        else:
            # episode_concurrency=1 keeps every request on one history at a time, so vLLM's prefix
            # cache reuses it (large win for full-context, whose prompts share a long history).
            ew = episode_concurrency or concurrency
            with ThreadPoolExecutor(max_workers=min(ew, len(work) or 1)) as pool:
                list(pool.map(lambda w: episode(*w), work))
    bar.close()
    summary = summarize(rows)
    extractor = getattr(memory, "client", None)
    summary.update(system=memory.name, budget_frac=budget_frac, read_budget=read_budget,
                   episodes=len(episodes), complete=len(rows) == sum(len(e.questions) for e in episodes),
                   builds=builds, concurrency=concurrency, seconds_this_session=round(time.time() - t0, 1),
                   reader_usage_this_session=reader.usage(),
                   extractor_usage_this_session=extractor.usage() if extractor is not None else None,
                   judge_usage_this_session=judge_client.usage() if judge_client else None)
    summary["failed_episodes"] = failed
    if forget_stats:
        summary["forgetting"] = {k: sum(f.get(k, 0) for f in forget_stats)
                                 for k in ("moves", "overrides") if any(k in f for f in forget_stats)}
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
