"""One format for every benchmark: a stream of timestamped turns, then questions.

An Episode is the unit a memory system sees from empty to full. In LoCoMo that is one
conversation with all its questions; in LongMemEval it is one question with its own history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Turn:
    turn_id: str            # stable id, e.g. "D3:12" (LoCoMo) or "<session_id>:<index>" (LongMemEval)
    session_id: str
    speaker: str            # speaker name, or "user" / "assistant"
    text: str
    timestamp: datetime | None = None


@dataclass
class Question:
    question_id: str
    question: str
    answer: str | None                  # None for unanswerable (adversarial / abstention) questions
    qtype: str                          # benchmark category name, e.g. "temporal", "knowledge-update"
    evidence: list[str] = field(default_factory=list)   # turn_ids (LoCoMo) or session ids (LongMemEval)
    asked_at: datetime | None = None
    unanswerable: bool = False
    adversarial_answer: str | None = None                 # LoCoMo category 5: the tempting wrong answer
    alt_answers: list[str] = field(default_factory=list)  # other accepted gold answers
    reader_note: str | None = None                        # benchmark rule shown to the reader (all systems)


@dataclass
class Episode:
    episode_id: str
    benchmark: str
    turns: list[Turn]
    questions: list[Question]
    meta: dict = field(default_factory=dict)

    def history_text(self) -> str:
        """The full history as one string, for full-context reading and token budgets."""
        lines = []
        last_session = None
        for t in self.turns:
            if t.session_id != last_session:
                stamp = t.timestamp.strftime("%Y-%m-%d %H:%M") if t.timestamp else "unknown date"
                lines.append(f"\n[Session {t.session_id}, {stamp}]")
                last_session = t.session_id
            lines.append(f"{t.speaker}: {t.text}")
        return "\n".join(lines).strip()
