"""Per-question wins and losses between two runs of the same questions.

    python scripts/per_question.py A/predictions.jsonl B/predictions.jsonl --metric judge_qwen8b_v2

Prints, for every question where the two runs score differently: which side won, the question
type, the question, the gold answer and both answers. Then counts by type. A question counts
as a win for a side when its score is higher by more than --margin.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load(path: str) -> dict:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["episode"], r["question_id"])] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--metric", default="f1")
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--quiet", action="store_true", help="counts only, no examples")
    args = ap.parse_args()
    ra, rb = load(args.a), load(args.b)
    keys = sorted(set(ra) & set(rb))
    na, nb = args.names
    wins = {na: Counter(), nb: Counter()}
    same = 0
    for k in keys:
        a, b = ra[k], rb[k]
        sa, sb = a.get(args.metric, 0.0), b.get(args.metric, 0.0)
        if abs(sa - sb) <= args.margin:
            same += 1
            continue
        winner = na if sa > sb else nb
        wins[winner][a["qtype"]] += 1
        if not args.quiet:
            print(f"\n[{winner} better] {a['qtype']}  {k[0]}")
            print(f"  Q: {a['question']}\n  gold: {a['gold']}")
            print(f"  {na} ({sa:.2f}): {a['pred']}\n  {nb} ({sb:.2f}): {b['pred']}")
    print(f"\n{len(keys)} questions, metric {args.metric}: {same} scored the same")
    for name in (na, nb):
        total = sum(wins[name].values())
        print(f"  {name} better on {total}: " + ", ".join(f"{t} {c}" for t, c in wins[name].most_common()))


if __name__ == "__main__":
    main()
