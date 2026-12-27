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

from laddermem.data import load_locomo, load_longmemeval
from laddermem.eval.runner import run
from laddermem.llm import ChatClient
from laddermem.memory import SYSTEMS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--benchmark", choices=["locomo", "longmemeval_s", "longmemeval_oracle"], default="locomo")
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="rag")
    ap.add_argument("--limit", type=int, default=None, help="number of episodes (conversations or questions)")
    ap.add_argument("--budget", type=float, default=1.0, help="storage budget as a fraction of the history")
    ap.add_argument("--read-budget", type=int, default=None)
    ap.add_argument("--no-adversarial", action="store_true", help="drop LoCoMo category 5")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.benchmark == "locomo":
        episodes = load_locomo(cfg["data"]["locomo"], include_adversarial=not args.no_adversarial)
    else:
        episodes = load_longmemeval(cfg["data"][args.benchmark])
    if args.limit:
        episodes = episodes[: args.limit]

    rc = cfg["reader"]
    reader = ChatClient(base_url=args.base_url or rc["base_url"], model=args.model or rc["model"],
                        temperature=rc["temperature"], max_tokens=rc["max_tokens"])
    judge = None
    if args.judge or cfg["judge"]["enabled"]:
        jc = cfg["judge"]
        judge = ChatClient(base_url=jc["base_url"], model=jc["model"], max_tokens=4)

    read_budget = args.read_budget or cfg["memory"]["read_budget_tokens"]
    if args.system == "full_context":
        read_budget = args.read_budget or 30000   # whole history up to the reader's window
    kwargs = {"tokenizer": args.model or rc["model"]}
    if args.system == "rag":
        kwargs["embedder"] = cfg["rag"]["embedder"]
    memory = SYSTEMS[args.system](**kwargs)

    out = args.out or Path(cfg["output_dir"]) / args.benchmark / f"{args.system}_b{args.budget}"
    summary = run(memory, episodes, reader, out, budget_frac=args.budget, read_budget=read_budget,
                  judge_client=judge, tokenizer=args.model or rc["model"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
