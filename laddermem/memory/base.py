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
    # Attributes left out of a cached build and kept from the live instance on load: clients,
    # locks, derived indexes.
    _no_cache: tuple[str, ...] = ("_init_kwargs",)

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

    def prepare(self) -> None:
        """Called after a build is finished (and cached) or loaded from the cache: turns the canonical
        build into this variant's starting state. The cache always holds the canonical build, so
        variants sharing a cache never see each other's changes."""
        return None

    def finish(self) -> None:
        """Called once after the last write of an episode, before forgetting and retrieval.
        Systems that batch their write work (e.g. LLM extraction per session) do it here."""
        return None

    @property
    def cache_tag(self) -> str:
        """Folder name for cached builds; include anything that changes the build (model, prompt)."""
        return self.name

    @property
    def build_tag(self) -> str:
        """Folder name for cached built memories; defaults to cache_tag."""
        return self.cache_tag

    def fresh(self) -> "Memory":
        """A new, empty instance with the same settings, for processing episodes in parallel."""
        return type(self)(**getattr(self, "_init_kwargs", {}))

    def reset(self) -> None:
        """Clear all state before a new episode."""
        self.__init__(**getattr(self, "_init_kwargs", {}))

    # Caching of the built memory (before forgetting). The default pickles the object's state;
    # a system holding unpicklable objects (a loaded model, a client) overrides these two methods.
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        state = {k: v for k, v in self.__dict__.items() if k not in self._no_cache}
        with tmp.open("wb") as f:
            pickle.dump(state, f)
        tmp.replace(path)          # atomic, so a session that dies mid-write leaves no half file

    def load(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        with path.open("rb") as f:
            state = pickle.load(f)
        self.__dict__.update({k: v for k, v in state.items() if k not in self._no_cache})
        return True
