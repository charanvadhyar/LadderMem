"""Full-context baseline: keep every turn and hand the reader as much of the history as fits.

When the history is longer than read_budget, the most recent turns are kept; such runs must be
reported as truncated full-context.
"""

from __future__ import annotations

from ..data.schema import Question, Turn
from ..tokens import count_tokens, say_date
from .base import Memory, Passage


class FullContextMemory(Memory):
    name = "full_context"

    def __init__(self, tokenizer: str | None = None):
        self._init_kwargs = {"tokenizer": tokenizer}
        self.tokenizer = tokenizer
        self.turns: list[Turn] = []
        self._lines: list[str] = []
        self._tokens: list[int] = []
        self.truncated = False

    def write(self, turn: Turn) -> None:
        line = f"[{say_date(turn.timestamp)}] {turn.speaker}: {turn.text}"
        self.turns.append(turn)
        self._lines.append(line)
        self._tokens.append(count_tokens(line, self.tokenizer))

    def retrieve(self, question: Question, read_budget: int) -> list[Passage]:
        kept, total = [], 0
        for i in range(len(self._lines) - 1, -1, -1):   # newest first, then restore order
            if total + self._tokens[i] > read_budget:
                self.truncated = True
                break
            kept.append(i)
            total += self._tokens[i]
        kept.reverse()
        text = "\n".join(self._lines[i] for i in kept)
        return [Passage(text=text, source_ids=[self.turns[i].turn_id for i in kept])]

    def forget(self, budget_tokens: int) -> dict:
        """Under a storage budget keep only the newest turns (a sliding window)."""
        used, drop = sum(self._tokens), 0
        while used > budget_tokens and drop < len(self._tokens):
            used -= self._tokens[drop]
            drop += 1
        self.turns, self._lines, self._tokens = self.turns[drop:], self._lines[drop:], self._tokens[drop:]
        return {"moves": drop, "end_tokens": used}

    def stored_tokens(self) -> int:
        return sum(self._tokens)
