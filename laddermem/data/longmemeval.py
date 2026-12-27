"""Loader for LongMemEval (xiaowu0162/longmemeval-cleaned): oracle, S and M files.

Each of the 500 instances becomes one Episode with its own history. Sessions are sorted by
date before streaming, since the file does not always list them in time order.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .schema import Episode, Question, Turn


def _parse_date(s: str | None) -> datetime | None:
    """LongMemEval dates look like '2023/04/10 (Mon) 17:50'."""
    if not s:
        return None
    try:
        return datetime.strptime(s.split(" (")[0] + " " + s.split(") ")[-1], "%Y/%m/%d %H:%M")
    except (ValueError, IndexError):
        return None


def load_longmemeval(path: str | Path, limit: int | None = None) -> list[Episode]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if limit is not None:
        data = data[:limit]
    episodes: list[Episode] = []
    for inst in data:
        sessions = list(zip(inst["haystack_session_ids"], inst["haystack_dates"], inst["haystack_sessions"]))
        sessions.sort(key=lambda s: _parse_date(s[1]) or datetime.min)
        turns: list[Turn] = []
        evidence_turns: list[str] = []
        for sid, date, msgs in sessions:
            when = _parse_date(date)
            for j, m in enumerate(msgs):
                tid = f"{sid}:{j}"
                turns.append(Turn(turn_id=tid, session_id=sid, speaker=m["role"], text=m["content"], timestamp=when))
                if m.get("has_answer"):
                    evidence_turns.append(tid)
        qid = inst["question_id"]
        unanswerable = qid.endswith("_abs")
        q = Question(
            question_id=qid,
            question=inst["question"],
            answer=str(inst["answer"]),
            qtype=inst["question_type"],
            evidence=evidence_turns or list(inst.get("answer_session_ids", [])),
            asked_at=_parse_date(inst.get("question_date")),
            unanswerable=unanswerable,
        )
        episodes.append(Episode(
            episode_id=qid, benchmark="longmemeval", turns=turns, questions=[q],
            meta={"answer_session_ids": inst.get("answer_session_ids", [])},
        ))
    return episodes
