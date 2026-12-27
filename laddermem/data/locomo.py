"""Loader for LoCoMo (snap-research/locomo, data/locomo10.json).

Each of the 10 samples becomes one Episode: all sessions in order, then all questions.
Shared images are kept as text through their BLIP caption, since the reader is text-only.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from .schema import Episode, Question, Turn

# Category convention used by most follow-up work (Mem0, A-Mem, Memory-R1 and others).
CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

_SESSION_KEY = re.compile(r"^session_(\d+)$")


def _parse_date(s: str | None) -> datetime | None:
    """LoCoMo dates look like '1:56 pm on 8 May, 2023'."""
    if not s:
        return None
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            continue
    return None


def _turn_text(t: dict) -> str:
    text = t.get("text", "")
    if t.get("blip_caption"):
        text = f"{text} [shares an image: {t['blip_caption']}]".strip()
    return text


def load_locomo(path: str | Path, include_adversarial: bool = True) -> list[Episode]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    episodes: list[Episode] = []
    for sample in data:
        conv = sample["conversation"]
        session_nums = sorted(int(m.group(1)) for k in conv if (m := _SESSION_KEY.match(k)))
        turns: list[Turn] = []
        for n in session_nums:
            when = _parse_date(conv.get(f"session_{n}_date_time"))
            for t in conv[f"session_{n}"]:
                turns.append(Turn(turn_id=t["dia_id"], session_id=str(n), speaker=t["speaker"],
                                  text=_turn_text(t), timestamp=when))
        questions: list[Question] = []
        for i, q in enumerate(sample["qa"]):
            cat = int(q["category"])
            if cat == 5 and not include_adversarial:
                continue
            adversarial = cat == 5
            questions.append(Question(
                question_id=f"{sample['sample_id']}-q{i}",
                question=q["question"],
                answer=None if adversarial else str(q.get("answer")),
                qtype=CATEGORY_NAMES.get(cat, str(cat)),
                evidence=list(q.get("evidence", [])),
                unanswerable=adversarial,
                adversarial_answer=q.get("adversarial_answer"),
            ))
        episodes.append(Episode(
            episode_id=sample["sample_id"], benchmark="locomo", turns=turns, questions=questions,
            meta={"speakers": [conv.get("speaker_a"), conv.get("speaker_b")]},
        ))
    return episodes
