"""Run one memory system on one benchmark.

Example:
    python scripts/run_eval.py --benchmark locomo --system rag --limit 2 \
        --base-url http://localhost:8000/v1 --model Qwen/Qwen3-8B
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from laddermem.data import load_locomo, load_longmemeval, load_memoryagentbench
from laddermem.eval.runner import run
from laddermem.llm import ChatClient
from laddermem.memory import SYSTEMS


def stratified(episodes, n, seed=0):
    """Take episodes round-robin over the type of their first question, so a small pilot of
    LongMemEval covers every question type (the file is sorted by type)."""
    import random
    groups = {}
    for ep in episodes:
        groups.setdefault(ep.questions[0].qtype if ep.questions else "", []).append(ep)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    out, keys = [], sorted(groups)
    while len(out) < min(n, len(episodes)):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def per_type(episodes, n, take_all, seed=0):
    """n episodes of each question type (seeded shuffle), every episode of the types in take_all."""
    import random
    groups = {}
    for ep in episodes:
        groups.setdefault(ep.questions[0].qtype if ep.questions else "", []).append(ep)
    out = []
    for t in sorted(groups):
        g = list(groups[t])
        if t not in take_all:
            random.Random(seed).shuffle(g)
            g = g[:n]
        out.extend(g)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--benchmark", choices=["locomo", "longmemeval_s", "longmemeval_oracle", "factconsolidation"],
                    default="locomo")
    ap.add_argument("--lengths", nargs="*", default=None,
                    help="factconsolidation only: stream lengths to load, e.g. 6k 32k")
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="rag")
    ap.add_argument("--limit", type=int, default=None, help="first N episodes (conversations or questions)")
    ap.add_argument("--split", choices=["dev", "test"], default=None,
                    help="only the episodes of this half of configs/ku_split.json (knowledge-update questions)")
    ap.add_argument("--per-type", type=int, default=None,
                    help="N episodes of each question type (fixed seed), plus every episode of --all-of types")
    ap.add_argument("--all-of", nargs="*", default=[], help="question types to take in full, e.g. knowledge-update")
    ap.add_argument("--sample", type=int, default=None,
                    help="N episodes spread evenly over question types (fixed seed); for pilots")
    ap.add_argument("--budget", type=float, default=1.0, help="storage budget as a fraction of the history")
    ap.add_argument("--read-budget", type=int, default=None)
    ap.add_argument("--no-adversarial", action="store_true", help="drop LoCoMo category 5")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--out", default=None, help="results folder; on Colab point it at Google Drive")
    ap.add_argument("--cache-dir", default=None, help="where built memories are cached (Drive on Colab)")
    ap.add_argument("--fresh", action="store_true", help="ignore earlier answers in --out and start over")
    ap.add_argument("--concurrency", type=int, default=16,
                    help="LLM requests in flight at once; vLLM batches them (1 = sequential)")
    ap.add_argument("--episode-concurrency", type=int, default=None,
                    help="episodes processed at once (default: --concurrency; full_context defaults to 1 "
                         "so vLLM's prefix cache reuses each history)")
    ap.add_argument("--provider", choices=["openai", "anthropic"], default="openai",
                    help="reader API: openai-compatible (vLLM) or the Claude API (ANTHROPIC_API_KEY)")
    ap.add_argument("--judge-provider", choices=["openai", "anthropic"], default=None)
    ap.add_argument("--judge-model", default=None, help="e.g. claude-haiku-5-5")
    ap.add_argument("--plain-api", action="store_true",
                    help="send no Qwen/vLLM-specific options (for hosted OpenAI-compatible APIs)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.benchmark == "factconsolidation":
        episodes = load_memoryagentbench(cfg["data"].get("factconsolidation",
                                         "data/memoryagentbench/Conflict_Resolution.parquet"), args.lengths)
    elif args.benchmark == "locomo":
        episodes = load_locomo(cfg["data"]["locomo"], include_adversarial=not args.no_adversarial)
    else:
        episodes = load_longmemeval(cfg["data"][args.benchmark])
    if args.split:
        split = json.load(open(Path(__file__).resolve().parents[1] / "configs" / "ku_split.json"))
        ids = set(split[args.split])
        episodes = [e for e in episodes if e.episode_id in ids]
    elif args.per_type is not None:
        episodes = per_type(episodes, args.per_type, set(args.all_of))
    elif args.sample:
        episodes = stratified(episodes, args.sample)
    elif args.limit:
        episodes = episodes[: args.limit]

    rc = cfg["reader"]
    extra = {} if args.plain_api else None
    reader = ChatClient(base_url=args.base_url or rc["base_url"], model=args.model or rc["model"],
                        temperature=rc["temperature"], max_tokens=rc["max_tokens"],
                        extra_body={} if args.provider == "anthropic" else extra,
                        max_concurrent=args.concurrency, provider=args.provider)
    judge = None
    if args.judge or cfg["judge"]["enabled"]:
        jc = cfg["judge"]
        jp = args.judge_provider or jc.get("provider", "openai")
        judge = ChatClient(base_url=jc["base_url"], model=args.judge_model or jc["model"], max_tokens=256 if jp == "anthropic" else 8,
                           extra_body={} if jp == "anthropic" else extra,
                           max_concurrent=args.concurrency, provider=jp)

    read_budget = args.read_budget or cfg["memory"]["read_budget_tokens"]
    if args.system == "full_context":
        read_budget = args.read_budget or 30000   # whole history up to the reader's window
    # Budgets are always counted with one tokenizer, whatever model reads, so runs stay comparable.
    budget_tok = cfg.get("budget_tokenizer", rc["model"])
    kwargs = {"tokenizer": budget_tok}
    if args.system in ("rag", "rag_random"):
        kwargs["embedder"] = cfg["rag"]["embedder"]
    if args.system.startswith("laddermem") or args.system == "rag_summaries":
        ec = cfg.get("extractor", {})
        kwargs["client"] = ChatClient(base_url=ec.get("base_url") or args.base_url or rc["base_url"],
                                      # the extractor is the open model even when a Claude model reads,
                                      # so a Claude-reader run reuses the cached graphs
                                      model=ec.get("model") or (rc["model"] if args.provider == "anthropic"
                                                                else args.model or rc["model"]), temperature=0.0,
                                      max_tokens=ec.get("max_tokens", 1500), extra_body=extra,
                                      max_concurrent=args.concurrency)
        kwargs["chunk_tokens"] = ec.get("chunk_tokens", 6000)
        cdir = args.cache_dir or cfg.get("cache_dir")
        kwargs["extract_cache"] = str(Path(cdir) / "extract") if cdir else None
    memory = SYSTEMS[args.system](**kwargs)

    out = args.out or Path(cfg["output_dir"]) / args.benchmark / f"{args.system}_b{args.budget}"
    summary = run(memory, episodes, reader, out, budget_frac=args.budget, read_budget=read_budget,
                  judge_client=judge, tokenizer=budget_tok, resume=not args.fresh,
                  cache_dir=args.cache_dir or cfg.get("cache_dir"), concurrency=args.concurrency,
                  episode_concurrency=args.episode_concurrency or (1 if args.system == "full_context" else None))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
