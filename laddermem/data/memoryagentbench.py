"""MemoryAgentBench, conflict resolution split (FactConsolidation), MIT licence.

Each length (6k, 32k, 64k, 262k) is one numbered fact stream, shared by a single-hop (sh) and a
multi-hop (mh) set of 100 questions; later facts overwrite earlier ones and the gold answers follow
the overwrites. Here each length becomes one episode with both question sets (200 questions), so
its memory is built once. Facts are grouped into sessions of SESSION_FACTS in stream order, with
increasing times, and keep their numbers in the text. Every system's reader is told the
benchmark's rule (reader_note).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

from .schema import Episode, Question, Turn

SESSION_FACTS = 25
READER_NOTE = ("These excerpts are numbered facts. A fact with a higher number is newer: when facts "
               "conflict, the newer one replaces the older one. Answer using the newest facts.")
_LINE = re.compile(r"^(\d+)\.\s+(.*\S)\s*$")


def _rows(path: Path) -> list[dict]:
    try:
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    except ImportError:  # pragma: no cover
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()


def parse_facts(context: str) -> list[tuple[int, str]]:
    return [(int(m.group(1)), m.group(2)) for line in context.splitlines() if (m := _LINE.match(line.strip()))]


def load_memoryagentbench(path: str | Path, lengths: list[str] | None = None) -> list[Episode]:
    rows = _rows(Path(path))
    by_len: dict[str, dict] = {}
    for r in rows:
        src = (r.get("metadata") or {}).get("source", "")
        m = re.match(r"factconsolidation_(sh|mh)_(\w+)$", src)
        if not m:
            continue
        hop, length = m.groups()
        if lengths and length not in lengths:
            continue
        ep = by_len.setdefault(length, {"context": r["context"], "questions": []})
        if ep["context"] != r["context"]:
            raise ValueError(f"sh and mh streams differ at {length}")
        for i, (q, golds) in enumerate(zip(r["questions"], r["answers"])):
            golds = [str(g) for g in (list(golds) if not isinstance(golds, str) else [golds])]
            ep["questions"].append(Question(
                question_id=f"{hop}{i:03d}", question=str(q), answer=golds[0],
                qtype="single-hop" if hop == "sh" else "multi-hop", alt_answers=golds[1:],
                reader_note=READER_NOTE))
    episodes = []
    base = datetime(2023, 1, 1, 9, 0)
    for length in sorted(by_len, key=lambda x: int(re.sub(r"\D", "", x) or 0)):
        facts = parse_facts(by_len[length]["context"])
        turns = []
        for j, (num, text) in enumerate(facts):
            sid = f"s{j // SESSION_FACTS:04d}"
            when = base + timedelta(days=j // SESSION_FACTS, minutes=j % SESSION_FACTS)
            turns.append(Turn(turn_id=f"f{num}", session_id=sid, speaker="facts", text=f"{num}. {text}",
                              timestamp=when))
        episodes.append(Episode(episode_id=f"fc_{length}", benchmark="factconsolidation", turns=turns, questions=by_len[length]["questions"]))
    return episodes
