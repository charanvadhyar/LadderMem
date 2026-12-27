"""The interface every memory system implements, so one runner can compare them all."""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from ..data.schema import Question, Turn


@dataclass
class Passage:
    """One piece of retrieved context, with the ids of the turns it came from."""
    text: str
    source_ids: list[str] = field(default_factory=list)
    score: float = 0.0


class Memory(ABC):
    name = "base"
    # Systems whose write phase is expensive (LLM extraction) set this to True so the runner caches
    # the built memory per episode and reuses it across budgets and restarts.
    cacheable = False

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

    # Caching of the built memory (before forgetting). The default pickles the object's state;
    # a system holding unpicklable objects (a loaded model, a client) overrides these two methods.
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as f:
            pickle.dump(self.__dict__, f)
        tmp.replace(path)          # atomic, so a session that dies mid-write leaves no half file

    def load(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        with path.open("rb") as f:
            self.__dict__.update(pickle.load(f))
        return True
