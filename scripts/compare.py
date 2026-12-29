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
    ap.add_argument("--disagree", action="store_true",
                    help="with --show: only questions where the first two systems score differently")
    ap.add_argument("--exclude-episodes", nargs="*", default=[], help="e.g. the dev conversation")
    ap.add_argument("--bootstrap", type=int, default=10000,
                    help="paired bootstrap resamples for the difference of each system vs the first")
    args = ap.parse_args()

    runs = {s: load(Path(args.folder) / s / "predictions.jsonl") for s in args.systems}
    shared = {k for k in set.intersection(*(set(r) for r in runs.values())) if k[0] not in args.exclude_episodes}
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
    def per_episode(s):
        return {k[0]: runs[s][k] for k in shared}.values()
    if any(r.get("budget_tokens") for s in args.systems for r in per_episode(s)):
        used = [mean(r["stored_tokens"] / r["history_tokens"] for r in per_episode(s)) for s in args.systems]
        over = [sum(r["stored_tokens"] > r["budget_tokens"] for r in per_episode(s)) for s in args.systems]
        n_ep = len({k[0] for k in shared})
        print(f"{'stored / history':26s} {'':4s} " + " ".join(f"{v:12.3f}" for v in used))
        print(f"{'episodes over budget':26s} {'':4s} " + " ".join(f"{f'{v}/{n_ep}':>12s}" for v in over))
    ans = [k for k in shared if not runs[args.systems[0]][k]["unanswerable"]]
    if ans:
        f1a = [mean(runs[s][k].get(args.metric, 0.0) for k in ans) for s in args.systems]
        abst = [mean(float(says_unanswerable(runs[s][k]["pred"])) for k in ans) for s in args.systems]
        print(f"{'answerable only':26s} {len(ans):4d} " + " ".join(f"{v:12.3f}" for v in f1a))
        print(f"{'says not mentioned (ans.)':26s} {'':4s} " + " ".join(f"{v:12.3f}" for v in abst))

    if args.bootstrap and len(args.systems) > 1:
        import random
        base = args.systems[0]
        print(f"\nPaired bootstrap vs {base} ({args.bootstrap} resamples, resampling whole episodes):")
        by_ep = defaultdict(list)
        for k in shared:
            by_ep[k[0]].append(k)
        eps = sorted(by_ep)
        rng = random.Random(0)
        for s in args.systems[1:]:
            for label, keep in (("all", lambda k: True),
                                ("answerable", lambda k: not runs[base][k]["unanswerable"])):
                diff = {e: [runs[s][k].get(args.metric, 0) - runs[base][k].get(args.metric, 0)
                            for k in by_ep[e] if keep(k)] for e in eps}
                obs = mean(d for e in eps for d in diff[e]) if any(diff.values()) else 0.0
                if len(eps) > 1:   # resample conversations / questions as clusters
                    units = eps
                    draw = lambda: [d for e in rng.choices(units, k=len(units)) for d in diff[e]]
                else:              # one episode: resample questions
                    flat = diff[eps[0]]
                    draw = lambda: rng.choices(flat, k=len(flat))
                boots = sorted(mean(x) if x else 0.0 for x in (draw() for _ in range(args.bootstrap)))
                lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
                p = 2 * min(sum(b <= 0 for b in boots), sum(b >= 0 for b in boots)) / len(boots)
                print(f"  {s:12s} - {base:12s} {label:10s} {obs:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p~{min(p, 1):.3f}")

    if args.show:
        print(f"\nExamples, {args.show}:")
        ks = sorted(types.get(args.show, []))
        if args.disagree and len(args.systems) > 1:
            a, b = args.systems[:2]
            ks = [k for k in ks if abs(runs[a][k].get(args.metric, 0) - runs[b][k].get(args.metric, 0)) > 0.2]
        ks = ks[: args.examples]
        for k in ks:
            r0 = runs[args.systems[0]][k]
            print(f"\nQ: {r0['question']}\n   gold: {r0['gold']}")
            for s in args.systems:
                print(f"   {s:12s} ({runs[s][k].get(args.metric, 0):.2f}): {runs[s][k]['pred']}")


if __name__ == "__main__":
    main()
