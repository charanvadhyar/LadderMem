"""The interface every memory system implements, so one runner can compare them all."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..data.schema import Question, Turn


@dataclass
class Passage:
    """One piece of retrieved context, with the ids of the turns it came from."""
    text: str
    source_ids: list[str] = field(default_factory=list)
    score: float = 0.0


class Memory(ABC):
    name = "base"

    @abstractmethod
    def write(self, turn: Turn) -> None:
        """Ingest one turn, in time order."""

    def forget(self, budget_tokens: int) -> None:
        """Shrink storage to at most budget_tokens. Systems without forgetting ignore this."""
        return None

    @abstractmethod
    def retrieve(self, question: Question, read_budget: int) -> list[Passage]:
        """Return context for the reader, at most read_budget tokens in total."""

    @abstractmethod
    def stored_tokens(self) -> int:
        """Current storage size in tokens."""

    def reset(self) -> None:
        """Clear all state before a new episode."""
        self.__init__(**getattr(self, "_init_kwargs", {}))
