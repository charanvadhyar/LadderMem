"""Print version links (supersessions) from cached LadderMem graphs, to judge by eye how many are real.

    python scripts/inspect_links.py /content/drive/MyDrive/laddermem/cache --benchmark longmemeval_s \
        --sample 30 --only-episodes-in results/lme_ku/longmemeval_s/b1.0/laddermem/predictions.jsonl

For each sampled link it shows the entity and attribute, the old and new value with their dates,
and the start of the turn each came from. Mark each one: R (real update), F (false: different
things), ? (can't tell). Also prints links per history.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laddermem.memory import GraphMemory  # noqa: E402


def turn_text(mem: GraphMemory, node) -> str:
    inf = mem.info[node.node_id]
    tids = inf.cited or inf.owned
    if not tids:
        return ""
    t = mem.turns.get(tids[0])
    return f"{t.speaker}: {t.text[:160]}" if t else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir")
    ap.add_argument("--benchmark", default="longmemeval_s", help="only used to name the output")
    ap.add_argument("--sample", type=int, default=30)
    ap.add_argument("--build", default="b3", help="build version folder suffix, e.g. b2 or b3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-episodes-in", default=None, help="a predictions.jsonl: use only its episodes")
    args = ap.parse_args()

    builds = sorted(Path(args.cache_dir).glob(f"laddermem_x2_*_{args.build}"))
    if not builds:
        sys.exit(f"no cached LadderMem builds under {args.cache_dir}")
    folder = builds[0]
    wanted = None
    if args.only_episodes_in:
        wanted = {json.loads(l)["episode"] for l in open(args.only_episodes_in) if l.strip()}
    files = [p for p in sorted(folder.glob("*.pkl")) if wanted is None or p.stem in wanted]

    links, per_history = [], []
    for p in files:
        mem = GraphMemory()
        if not mem.load(p):
            continue
        n = 0
        for node in mem.nodes:
            if node.superseded_by is not None:
                links.append((p.stem, mem, node, node.superseded_by))
                n += 1
        per_history.append(n)

    print(f"{len(files)} histories from {folder.name}; {len(links)} version links")
    if per_history:
        per_history.sort()
        print(f"links per history: median {per_history[len(per_history) // 2]}, max {per_history[-1]}, "
              f"histories with none {sum(1 for x in per_history if x == 0)}")
    random.Random(args.seed).shuffle(links)
    for i, (ep, mem, old, new) in enumerate(links[: args.sample], 1):
        a, b = mem.info[old.node_id], mem.info[new.node_id]
        print(f"\n[{i}] {ep}   {a.entity} / {a.attribute}")
        print(f"    old: {a.value!r:40s} ({a.when or old.valid_from})   {turn_text(mem, old)}")
        print(f"    new: {b.value!r:40s} ({b.when or new.valid_from})   {turn_text(mem, new)}")
        print("    R / F / ?  ->")


if __name__ == "__main__":
    main()
