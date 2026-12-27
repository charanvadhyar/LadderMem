"""Compare systems on the questions they all answered, by type, with example disagreements.

Example (on Colab):
    python scripts/compare.py /content/drive/MyDrive/laddermem/results/pilot/locomo \
        --systems rag laddermem full_context --show temporal --examples 5
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laddermem.eval.metrics import says_unanswerable


def load(path: Path) -> dict:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[(r["episode"], r["question_id"])] = r
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="a benchmark folder holding one sub-folder per system")
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--metric", default="f1")
    ap.add_argument("--show", default=None, help="question type to print examples for")
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()

    runs = {s: load(Path(args.folder) / s / "predictions.jsonl") for s in args.systems}
    shared = set.intersection(*(set(r) for r in runs.values()))
    print(f"{len(shared)} questions answered by all of: {', '.join(args.systems)}")
    if not shared:
        return
    types = defaultdict(list)
    for k in shared:
        types[runs[args.systems[0]][k]["qtype"]].append(k)

    head = f"{'type':26s} {'n':>4s} " + " ".join(f"{s[:12]:>12s}" for s in args.systems)
    print(head + "\n" + "-" * len(head))
    for t in sorted(types) + ["ALL"]:
        ks = list(shared) if t == "ALL" else types[t]
        vals = [mean(runs[s][k].get(args.metric, 0.0) for k in ks) for s in args.systems]
        print(f"{t:26s} {len(ks):4d} " + " ".join(f"{v:12.3f}" for v in vals))
    rec = []
    for s in args.systems:
        ks = [k for k in shared if runs[s][k]["evidence"]]
        rec.append(mean(len(set(runs[s][k]["evidence"]) & set(runs[s][k]["retrieved_ids"])) /
                        len(runs[s][k]["evidence"]) for k in ks) if ks else float("nan"))
    print(f"{'evidence recall':26s} {'':4s} " + " ".join(f"{v:12.3f}" for v in rec))
    ans = [k for k in shared if not runs[args.systems[0]][k]["unanswerable"]]
    if ans:
        f1a = [mean(runs[s][k].get(args.metric, 0.0) for k in ans) for s in args.systems]
        abst = [mean(float(says_unanswerable(runs[s][k]["pred"])) for k in ans) for s in args.systems]
        print(f"{'answerable only':26s} {len(ans):4d} " + " ".join(f"{v:12.3f}" for v in f1a))
        print(f"{'says not mentioned (ans.)':26s} {'':4s} " + " ".join(f"{v:12.3f}" for v in abst))

    if args.show:
        print(f"\nExamples, {args.show}:")
        ks = sorted(types.get(args.show, []))[: args.examples]
        for k in ks:
            r0 = runs[args.systems[0]][k]
            print(f"\nQ: {r0['question']}\n   gold: {r0['gold']}")
            for s in args.systems:
                print(f"   {s:12s} ({runs[s][k].get(args.metric, 0):.2f}): {runs[s][k]['pred']}")


if __name__ == "__main__":
    main()
