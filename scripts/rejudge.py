"""Add an LLM-judge score to saved answers, without generating new ones.

Each row of every predictions.jsonl under the given folders gets a field named judge_<tag>
(1.0 correct, 0.0 wrong); compare.py can then report it with --metric judge_<tag>. Rows that
already have the field are skipped, so the script resumes. The file is rewritten atomically.

Provisional use (open model already being served):
    python scripts/rejudge.py results/lme_ku --tag qwen8b --model Qwen/Qwen3-8B
Final use (Claude judge, ANTHROPIC_API_KEY set):
    python scripts/rejudge.py results/lme_ku --tag haiku55 --provider anthropic --model claude-haiku-5-5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laddermem.data.schema import Question  # noqa: E402
from laddermem.eval.judge import judge  # noqa: E402
from laddermem.llm.client import ChatClient  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()

    client = ChatClient(base_url=args.base_url, model=args.model, temperature=0.0,
                        max_tokens=256 if args.provider == "anthropic" else 8,
                        extra_body={} if args.provider == "anthropic" else None,
                        max_concurrent=args.concurrency, provider=args.provider)
    key = f"judge_{args.tag}"
    files = sorted({p for f in args.folders for p in Path(f).rglob("predictions.jsonl")})
    for path in files:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        todo = [r for r in rows if key not in r]
        if todo:
            def one(r):
                q = Question(r["question_id"], r["question"], r["gold"], r["qtype"],
                             unanswerable=r.get("unanswerable", False))
                r[key] = float(judge(client, q, r["pred"]))
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                list(pool.map(one, todo))
            tmp = path.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows), encoding="utf-8")
            os.replace(tmp, path)
        acc = sum(r[key] for r in rows) / max(len(rows), 1)
        print(f"{str(path.parent):90s} {len(rows):5d} rows  {key} {acc:.3f}  (judged now: {len(todo)})")
    print("judge usage:", client.usage())


if __name__ == "__main__":
    main()
