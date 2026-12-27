"""Naive RAG baseline: round-level chunks retrieved by BM25 or a dense embedder.

A round is one turn plus the next turn by the other speaker (in LongMemEval, a user message and
the assistant reply), which LongMemEval found to work better than whole sessions.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ..data.schema import Question, Turn
from ..tokens import count_tokens, say_date
from .base import Memory, Passage

_WORD = re.compile(r"[a-z0-9]+")


_STOP = set("a an the and or of to in on at for with by from is are was were be been am do does did has have "
             "had i you he she it we they me him her us them my your his its our their what which who whom "
             "when where why how this that these those".split())


def _stem(w: str) -> str:
    """A light suffix stripper, so "camped", "camping" and "camps" all match "camp"."""
    for suf, keep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""), ("ly", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)] + keep
            if keep == "" and len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]                    # "swimming" -> "swimm" -> "swim"
            break
    return w


def _tok(s: str) -> list[str]:
    """Tokens for BM25 (used by every system): lower case, stop words dropped, lightly stemmed."""
    return [_stem(w) for w in _WORD.findall(s.lower()) if w not in _STOP]


class _BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / max(len(docs), 1)
        df = Counter(w for d in docs for w in set(d))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for w in query:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out


class RAGMemory(Memory):
    """RAG over round chunks. Under a storage budget it drops whole chunks:
    forget_policy="fifo" drops the oldest first (the usual sliding-window baseline),
    "random" drops a seeded random choice (a floor any forgetting policy should beat)."""
    name = "rag"

    def __init__(self, embedder: str = "bm25", tokenizer: str | None = None, forget_policy: str = "fifo",
                 seed: int = 0):
        self._init_kwargs = {"embedder": embedder, "tokenizer": tokenizer, "forget_policy": forget_policy,
                             "seed": seed}
        self.forget_policy, self.seed = forget_policy, seed
        self.embedder_name, self.tokenizer = embedder, tokenizer
        self.chunks: list[Passage] = []
        self._pending: Turn | None = None
        self._model = None

    def _chunk(self, turns: list[Turn]) -> Passage:
        text = f"[{say_date(turns[0].timestamp)}] " + " ".join(f"{t.speaker}: {t.text}" for t in turns)
        return Passage(text=text, source_ids=[t.turn_id for t in turns])

    def write(self, turn: Turn) -> None:
        if self._pending is None:
            self._pending = turn
            return
        if turn.speaker != self._pending.speaker and turn.session_id == self._pending.session_id:
            self.chunks.append(self._chunk([self._pending, turn]))
            self._pending = None
        else:
            self.chunks.append(self._chunk([self._pending]))
            self._pending = turn

    def finish(self) -> None:
        self._flush()

    def forget(self, budget_tokens: int) -> dict:
        self._flush()
        sizes = [count_tokens(c.text, self.tokenizer) for c in self.chunks]
        used, start = sum(sizes), len(self.chunks)
        order = list(range(len(self.chunks)))          # chunks are in time order: oldest first
        if self.forget_policy == "random":
            import random
            random.Random(self.seed).shuffle(order)
        drop = set()
        for i in order:
            if used <= budget_tokens:
                break
            drop.add(i)
            used -= sizes[i]
        self.chunks = [c for i, c in enumerate(self.chunks) if i not in drop]
        return {"moves": len(drop), "start_chunks": start, "end_tokens": used}

    def _flush(self) -> None:
        if self._pending is not None:
            self.chunks.append(self._chunk([self._pending]))
            self._pending = None

    def _scores(self, query: str) -> list[float]:
        if self.embedder_name == "bm25":
            return _BM25([_tok(c.text) for c in self.chunks]).scores(_tok(query))
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.embedder_name)
        import numpy as np
        docs = self._model.encode([c.text for c in self.chunks], normalize_embeddings=True)
        q = self._model.encode([query], normalize_embeddings=True)[0]
        return list(np.asarray(docs) @ q)

    def retrieve(self, question: Question, read_budget: int) -> list[Passage]:
        self._flush()
        if not self.chunks:
            return []
        scores = self._scores(question.question)
        ranked = sorted(range(len(self.chunks)), key=lambda i: -scores[i])
        picked, total = [], 0
        for i in ranked:
            n = count_tokens(self.chunks[i].text, self.tokenizer)
            if total + n > read_budget:
                continue
            picked.append(i)
            total += n
        # Present in time order, as the reader expects a chronology.
        picked.sort()
        return [Passage(text=self.chunks[i].text, source_ids=self.chunks[i].source_ids, score=float(scores[i]))
                for i in picked]

    def stored_tokens(self) -> int:
        self._flush()
        return sum(count_tokens(c.text, self.tokenizer) for c in self.chunks)
