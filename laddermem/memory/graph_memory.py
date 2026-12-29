"""LadderMem: a versioned memory graph with chain-safe forgetting.

Build (once per episode, cached):
1. Turns are buffered per session. At finish(), every session is sent to the extractor LLM at
   once (long sessions are split into chunks), giving facts and a session summary.
2. Facts are added in time order. A state fact whose normalised (entity, attribute) key is
   single-valued and already has a different current value supersedes it: the old node stays,
   linked as history. The same value again only adds its turns to the existing node.
3. Each turn is owned by the first fact that cites it; turns no fact cites become turn nodes.

Storage levels follow the demotion ladder (graph/chain.py): VERBATIM keeps the fact and the text
of the turns it owns, FACT keeps only the triple, SUMMARY leaves it to its session summary,
REMOVED frees it. Session summaries are the top layer and are always kept.

forget() demotes nodes under the chain-safe rule until storage fits the budget. Until the learned
scorer exists, keep scores come from a fixed heuristic (keep_score_heuristic).

Retrieval scores every stored item (facts at their level, turn nodes, summaries) with BM25,
fills the read budget, then adds the current version of any superseded fact it picked, and shows
the items in time order with "replaced by" notes on old versions.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from pathlib import Path
from dataclasses import dataclass, field, replace
from datetime import datetime

from ..data.schema import Question, Turn
from ..graph.chain import FactNode, Level, check_invariant, forget_to_budget, link_supersession
from ..graph.extract import (PROMPT_VERSION, SessionExtraction, build_prompt, norm_attribute,
                             norm_entity, norm_value, parse)
from ..tokens import count_tokens, say_date
from .base import Memory, Passage
from .rag import _BM25, _tok

# Attributes with one current value: a new value replaces the old one. Kept to attributes that by
# definition hold one value at a time. Build b2 also listed plans_to, goal, uses, prefers, health,
# pet_name and favorite_*: inspection of 30 sampled links (29 Dec 2026) found all 30 false (two
# different plans, two foods, two pets chained as old and new), 8,466 links over 128 histories.
SINGLE_VALUED = {"works_at", "job_title", "lives_in", "studies_at", "relationship_status", "partner", "age"}

# Values the extractor sometimes emits for a missing fact; they never become facts.
PLACEHOLDER_VALUES = {"not mentioned", "none", "unknown", "n/a", "na", "null", "not specified",
                      "not stated", "unspecified", "no", ""}


# How many other facts with the same entity and attribute retrieval may add for each picked fact,
# so list questions ("where has Melanie camped?") see every session's answer, not only the best match.
SIBLINGS = 6

# Bump when the way a graph is built from extraction replies changes, so cached graphs are rebuilt
# (the replies themselves stay cached under PROMPT_VERSION and are reused).
# b3: narrower single-valued attributes and placeholder values dropped (see SINGLE_VALUED).
BUILD_VERSION = "b3"


# Verified links (laddermem_verified): one short LLM check per candidate pair.
VERIFY_VERSION = "1"
VERIFY_PROMPT = """Two facts were taken from a person's conversations, the second said later.

Older: {old}
Newer: {new}

Does the newer fact REPLACE the older one (the same thing changed, so the older value is no longer
true: a new job, a count that went up, a newer purchase of the same kind), are BOTH still true at
once (two different plans, two hobbies, two pets), or are they UNRELATED (different things, or not
about the person's own life, such as role-play, a pasted document or a question about someone else)?
Reply with exactly one word: REPLACES, BOTH or UNRELATED."""


def single_valued(attribute: str) -> bool:
    return attribute in SINGLE_VALUED


@dataclass
class NodeInfo:
    entity: str
    attribute: str
    value: str
    kind: str                         # "state", "event" or "turn"
    time: datetime | None
    session_id: str
    cited: list[str] = field(default_factory=list)   # turns the fact came from
    when: str = ""                                    # when the fact happened, as extracted
    owned: list[str] = field(default_factory=list)   # turns whose text this node stores


def _stamp(t: datetime | None) -> str:
    return say_date(t)


class GraphMemory(Memory):
    name = "laddermem"
    cacheable = True
    _no_cache = ("_init_kwargs", "client", "_index", "_index_lock", "extract_cache", "_by_id")

    # Ablation switches, set by the variant classes below
    ladder = True          # False: a fact is kept whole or not at all (no short-triple level)
    chain_safe = True      # False: forgetting ignores the order of versions
    summaries_only = False # True: store only session summaries
    random_scores = False  # True: keep scores are random, not the heuristic
    max_turn_tokens = 12000  # a single turn longer than this is split for extraction
    no_facts = False       # True: summaries plus raw turn-and-reply chunks only, oldest dropped first
    no_links = False       # True: version links removed (every version a separate, current fact)
    verify_links = False   # True: candidate links for any attribute, kept only if the LLM says REPLACES

    def __init__(self, client=None, tokenizer: str | None = None, chunk_tokens: int = 6000,
                 extract_max_tokens: int = 1500, extract_cache: str | None = None):
        self._init_kwargs = {"client": client, "tokenizer": tokenizer, "chunk_tokens": chunk_tokens,
                             "extract_max_tokens": extract_max_tokens, "extract_cache": extract_cache}
        # Replies cached on disk by prompt: LongMemEval histories share about 20% of their sessions.
        self.extract_cache = extract_cache
        self.client, self.tokenizer = client, tokenizer
        self.chunk_tokens, self.extract_max_tokens = chunk_tokens, extract_max_tokens
        self.turns: dict[str, Turn] = {}
        self.sessions: dict[str, list[str]] = {}          # session id -> turn ids, in order
        self.summaries: dict[str, str] = {}
        self.nodes: list[FactNode] = []
        self.owner: dict[str, str] = {}
        self.next_turn: dict[str, str] = {}
        self.info: dict[str, NodeInfo] = {}
        self.stats = {"sessions": 0, "chunks": 0, "chunks_from_cache": 0, "parse_failures": 0, "facts": 0, "supersessions": 0,
                      "reaffirmed": 0, "turn_nodes": 0}
        self._index = None
        self._index_lock = threading.Lock()

    @property
    def cache_tag(self) -> str:
        model = getattr(self.client, "model", "none")
        # "laddermem" for every variant: ablations share the same extraction and built graphs
        return f"laddermem_{PROMPT_VERSION}_{re.sub(r'[^A-Za-z0-9.-]+', '-', model)}"

    @property
    def build_tag(self) -> str:
        return f"{self.cache_tag}_{BUILD_VERSION}" + (f"v{VERIFY_VERSION}" if self.verify_links else "")

    def load(self, path) -> bool:
        ok = super().load(path)
        self._index = None
        return ok

    def prepare(self) -> None:
        self._apply_variant()
        self._index = None

    def _apply_variant(self) -> None:
        """Turn a built graph into this variant's starting state (cheap; done after build or load)."""
        if self.no_facts:
            # rebuild storage as summaries + turn-and-reply chunks, ignoring every extracted fact
            self.nodes, self.info = [], {}
            self.stats["turn_nodes"] = 0
            self._assign_turns_and_costs()
        if self.no_links:
            for n in self.nodes:
                n.supersedes = None
                n.superseded_by = None
        if not self.ladder:
            for n in self.nodes:                       # the triple-only level costs as much as the whole
                n.cost[Level.FACT] = n.cost[Level.VERBATIM]
        if self.summaries_only:
            for n in self.nodes:
                n.level = Level.REMOVED

    def _eff(self, n: FactNode) -> Level:
        """The level a node is shown at: without the ladder, FACT means kept whole."""
        return Level.VERBATIM if (not self.ladder and n.level == Level.FACT) else n.level

    # ---- write path -------------------------------------------------------------------
    def write(self, turn: Turn) -> None:
        self.turns[turn.turn_id] = turn
        self.sessions.setdefault(turn.session_id, []).append(turn.turn_id)

    def _pieces(self, t: Turn) -> list[Turn]:
        """A turn longer than a chunk (some LongMemEval assistant turns run to 15K tokens) is
        split into word windows that keep its turn id, so no extraction prompt overflows."""
        # Only turns that would overflow the server's window are split (12K tokens leaves room for
        # the prompt and a 1.5K reply in a 16K context), so every prompt that worked before is unchanged.
        n = count_tokens(t.text, self.tokenizer)
        if n <= self.max_turn_tokens:
            return [t]
        words = t.text.split()
        k = max(1, int(len(words) * self.chunk_tokens / n * 0.9))
        return [replace(t, text=" ".join(words[i:i + k])) for i in range(0, len(words), k)]

    def _chunks(self, turn_ids: list[str]) -> list[list[Turn]]:
        out, cur, used = [], [], 0
        for t in (piece for tid in turn_ids for piece in self._pieces(self.turns[tid])):
            n = count_tokens(t.text, self.tokenizer)
            if cur and used + n > self.chunk_tokens:
                out.append(cur)
                cur, used = [], 0
            cur.append(t)
            used += n
        if cur:
            out.append(cur)
        return out

    def _extract(self) -> dict[str, SessionExtraction]:
        jobs = [(sid, chunk) for sid, tids in self.sessions.items() for chunk in self._chunks(tids)]
        prompts = [build_prompt(c) for _, c in jobs]
        replies: list[str | None] = [None] * len(jobs)
        folder = Path(self.extract_cache) / self.cache_tag if self.extract_cache else None
        paths = [folder / f"{hashlib.sha1(pr.encode()).hexdigest()}.txt" for pr in prompts] if folder else []
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
            for i, path in enumerate(paths):
                if path.exists():
                    replies[i] = path.read_text(encoding="utf-8")
        todo = [i for i, r in enumerate(replies) if r is None]

        def keep(j: int, r: str) -> None:          # save each reply as soon as it arrives
            i = todo[j]
            replies[i] = r
            if folder:
                tmp = paths[i].with_name(f"{paths[i].name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(r, encoding="utf-8")
                tmp.replace(paths[i])

        fresh = self.client.chat_many([[{"role": "user", "content": prompts[i]}] for i in todo],
                                      max_tokens=self.extract_max_tokens, on_result=keep)
        for j, r in enumerate(fresh):
            if replies[todo[j]] is None:
                keep(j, r)
        self.stats["chunks_from_cache"] = len(jobs) - len(todo)
        merged: dict[str, SessionExtraction] = {}
        for (sid, chunk), reply in zip(jobs, replies):
            ex = parse(reply, sid, {t.turn_id for t in chunk})
            self.stats["parse_failures"] += not ex.ok
            m = merged.setdefault(sid, SessionExtraction(sid, [], ""))
            m.facts.extend(ex.facts)
            m.summary = (m.summary + " " + ex.summary).strip()
        self.stats["sessions"], self.stats["chunks"] = len(self.sessions), len(jobs)
        return merged

    def _session_time(self, sid: str) -> datetime | None:
        return self.turns[self.sessions[sid][0]].timestamp

    def finish(self) -> None:
        extracted = self._extract() if self.client is not None else {}
        order = sorted(self.sessions, key=lambda s: (self._session_time(s) or datetime.min))
        heads: dict[tuple[str, str], FactNode] = {}
        candidates: list[tuple[FactNode, FactNode]] = []
        for sid in order:
            ex = extracted.get(sid)
            if ex is None:
                continue
            self.summaries[sid] = ex.summary
            when = self._session_time(sid)
            turn_rank = {tid: i for i, tid in enumerate(self.sessions[sid])}
            for f in sorted(ex.facts, key=lambda f: min((turn_rank.get(t, 1e9) for t in f.turns), default=1e9)):
                if norm_value(f.value) in PLACEHOLDER_VALUES:
                    self.stats["placeholders_skipped"] = self.stats.get("placeholders_skipped", 0) + 1
                    continue
                key = (norm_entity(f.entity), norm_attribute(f.attribute))
                if self.verify_links:          # candidate: the latest fact with this entity and attribute
                    old = heads.get(key)
                else:
                    old = heads.get(key) if (f.kind == "state" and single_valued(key[1])) else None
                if old is not None and norm_value(self.info[old.node_id].value) == norm_value(f.value):
                    self.info[old.node_id].cited.extend(t for t in f.turns if t not in self.info[old.node_id].cited)
                    self.stats["reaffirmed"] += 1
                    continue
                node = FactNode(node_id=f"n{len(self.nodes)}", key=key if (f.kind == "state" or self.verify_links)
                                else (key[0], f"{key[1]}#{len(self.nodes)}"), value=f.value, valid_from=when)
                self.nodes.append(node)
                self.info[node.node_id] = NodeInfo(f.entity, f.attribute, f.value, f.kind, when, sid, list(f.turns),
                                                   when=f.when)
                self.stats["facts"] += 1
                if old is not None and self.verify_links:
                    candidates.append((old, node))
                elif old is not None:
                    link_supersession(old, node, when)
                    self.stats["supersessions"] += 1
                if self.verify_links or (f.kind == "state" and single_valued(key[1])):
                    heads[key] = node
        if self.verify_links and candidates:
            self._verify_and_link(candidates)
        self._assign_turns_and_costs()

    # ---- verified version links ---------------------------------------------------------
    def _fact_line(self, n: FactNode) -> str:
        inf = self.info[n.node_id]
        src = ""
        if inf.cited and inf.cited[0] in self.turns:
            t = self.turns[inf.cited[0]]
            src = f' (from {t.speaker}: "{t.text[:300]}")'
        return f"{inf.entity} - {inf.attribute.replace('_', ' ')}: {inf.value}, said {_stamp(inf.time)}{src}"

    def _verify_and_link(self, pairs: list[tuple[FactNode, FactNode]]) -> None:
        """Ask the LLM about each candidate pair; link only those where the newer fact replaces the
        older one. Replies are cached on disk by prompt, like extraction replies."""
        prompts = [VERIFY_PROMPT.format(old=self._fact_line(a), new=self._fact_line(b)) for a, b in pairs]
        replies: list[str | None] = [None] * len(pairs)
        folder = Path(self.extract_cache) / f"verify_{VERIFY_VERSION}_{self.cache_tag}" if self.extract_cache else None
        paths = [folder / f"{hashlib.sha1(pr.encode()).hexdigest()}.txt" for pr in prompts] if folder else []
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
            for i, path in enumerate(paths):
                if path.exists():
                    replies[i] = path.read_text(encoding="utf-8")
        todo = [i for i, r in enumerate(replies) if r is None]

        def keep(j: int, r: str) -> None:
            i = todo[j]
            replies[i] = r
            if folder:
                tmp = paths[i].with_name(f"{paths[i].name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(r, encoding="utf-8")
                tmp.replace(paths[i])

        fresh = self.client.chat_many([[{"role": "user", "content": prompts[i]}] for i in todo],
                                      max_tokens=8, on_result=keep) if todo else []
        for j, r in enumerate(fresh):
            if replies[todo[j]] is None:
                keep(j, r)
        verdicts = {"REPLACES": 0, "BOTH": 0, "UNRELATED": 0, "unparsed": 0}
        for (a, b), r in zip(pairs, replies):
            word = (r or "").strip().upper()
            v = next((k for k in ("REPLACES", "BOTH", "UNRELATED") if word.startswith(k)), "unparsed")
            verdicts[v] += 1
            if v == "REPLACES" and a.superseded_by is None and b.supersedes is None:
                link_supersession(a, b, b.valid_from)
                self.stats["supersessions"] += 1
        self.stats["candidate_links"] = len(pairs)
        self.stats["verdicts"] = verdicts

    def _assign_turns_and_costs(self) -> None:
        owner: dict[str, str] = {}
        for n in self.nodes:
            for t in self.info[n.node_id].cited:
                owner.setdefault(t, n.node_id)
        # Turns no fact cites become turn nodes, paired as a turn and the reply to it (as RAG
        # chunks are), so a question and its answer stay together.
        for sid in self.sessions:
            tids = self.sessions[sid]
            i = 0
            while i < len(tids):
                if tids[i] in owner:
                    i += 1
                    continue
                group = [tids[i]]
                nxt = tids[i + 1] if i + 1 < len(tids) else None
                if nxt and nxt not in owner and self.turns[nxt].speaker != self.turns[tids[i]].speaker:
                    group.append(nxt)
                t = self.turns[group[0]]
                node = FactNode(node_id=f"t{group[0]}", key=("_turn", group[0]), value="", valid_from=t.timestamp)
                self.nodes.append(node)
                self.info[node.node_id] = NodeInfo(t.speaker, "", "", "turn", t.timestamp, sid, list(group))
                for g in group:
                    owner[g] = node.node_id
                self.stats["turn_nodes"] += 1
                i += len(group)
        for tid, nid in owner.items():
            self.info[nid].owned.append(tid)
        self.owner = owner
        self.next_turn = {a: b for tids in self.sessions.values() for a, b in zip(tids, tids[1:])}
        for n in self.nodes:
            inf = self.info[n.node_id]
            inf.owned.sort(key=lambda t: self.sessions[inf.session_id].index(t)
                           if t in self.sessions[inf.session_id] else 0)
            turn_tok = sum(count_tokens(f"{self.turns[t].speaker}: {self.turns[t].text}", self.tokenizer)
                           for t in inf.owned)
            fact_tok = count_tokens(self._triple(inf), self.tokenizer) if inf.kind != "turn" else 0
            n.cost = {Level.VERBATIM: fact_tok + turn_tok, Level.FACT: fact_tok, Level.SUMMARY: 0, Level.REMOVED: 0}
        self._index = None

    def _context_turn(self, n: FactNode) -> str | None:
        """The reply right after a fact's last turn, shown with the fact when it is still stored verbatim."""
        inf = self.info[n.node_id]
        if not inf.owned:
            return None
        nxt = self.next_turn.get(inf.owned[-1])
        if nxt is None or nxt in inf.owned or self.turns[nxt].speaker == self.turns[inf.owned[-1]].speaker:
            return None
        by_id = getattr(self, "_by_id", None)
        if by_id is None or len(by_id) != len(self.nodes):
            by_id = self._by_id = {m.node_id: m for m in self.nodes}
        holder = by_id.get(self.owner.get(nxt))
        return nxt if holder is not None and self._eff(holder) == Level.VERBATIM else None

    # ---- storage and forgetting -------------------------------------------------------
    def summary_tokens(self) -> int:
        return sum(count_tokens(s, self.tokenizer) for s in self.summaries.values())

    def stored_tokens(self) -> int:
        return self.summary_tokens() + sum(n.tokens() for n in self.nodes)

    def keep_score_heuristic(self, n: FactNode) -> float:
        if self.random_scores:
            import random
            return random.Random(n.node_id).random()
        if self.no_facts:          # oldest first, as in the RAG baseline (forgetting divides by size,
            t = self.info[n.node_id].time          # so multiply it back to get pure time order)
            return (t.timestamp() if t else 0.0) * max(n.tokens(), 1)
        inf = self.info[n.node_id]
        base = {"state": 1.0, "event": 0.6, "turn": 0.3}[inf.kind]
        if not n.is_head:
            base *= 0.25
        return base

    def forget(self, budget_tokens: int, keep_score=None) -> dict:
        """Demote facts under the chain-safe rule until storage fits. Session summaries count
        against the budget too: when they alone exceed it, the oldest summaries are dropped, and
        the facts that only they still held (level SUMMARY) are removed with them. Dropping oldest
        first keeps the chain-safe order, as older versions always come from older sessions."""
        floor = self.summary_tokens()
        stats = forget_to_budget(self.nodes, max(budget_tokens - floor, 0), keep_score or self.keep_score_heuristic,
                                 chain_safe=self.chain_safe)
        dropped = 0
        if self.stored_tokens() > budget_tokens:
            for sid in sorted(self.summaries, key=lambda s: (self._session_time(s) or datetime.min)):
                if self.stored_tokens() <= budget_tokens:
                    break
                if not self.summaries[sid]:
                    continue
                self.summaries[sid] = ""
                dropped += 1
                for n in self.nodes:
                    if self.info[n.node_id].session_id == sid and n.level == Level.SUMMARY:
                        n.level = Level.REMOVED
            if self.chain_safe:
                check_invariant(self.nodes)
        stats.update(summary_tokens=floor, summaries_dropped=dropped,
                     met_budget=self.stored_tokens() <= budget_tokens)
        self._index = None
        return stats

    # ---- retrieval --------------------------------------------------------------------
    @staticmethod
    def _triple(inf: NodeInfo) -> str:
        on = f" (on {inf.when})" if inf.when else ""
        return f"{inf.entity} - {inf.attribute.replace('_', ' ')}: {inf.value}{on}"

    def _render(self, n: FactNode) -> str | None:
        inf = self.info[n.node_id]
        lvl = self._eff(n)
        if lvl <= Level.SUMMARY or (inf.kind == "turn" and lvl < Level.VERBATIM):
            return None
        if inf.kind == "turn":
            return f"[{_stamp(inf.time)}] " + " ".join(f"{self.turns[t].speaker}: {self.turns[t].text}"
                                                       for t in inf.owned)
        text = f"[{_stamp(inf.time)}] {self._triple(inf)}"
        if n.superseded_by is not None:
            head = n.chain()[-1]
            text += f" (later replaced: {self.info[head.node_id].value}, {_stamp(self.info[head.node_id].time)})"
        if lvl == Level.VERBATIM and inf.owned:
            shown = inf.owned + [c for c in [self._context_turn(n)] if c]
            text += "\n" + "\n".join(f"  {self.turns[t].speaker}: {self.turns[t].text}" for t in shown)
        return text

    def _items(self) -> list[tuple[str, list[str], datetime | None, FactNode | None]]:
        with self._index_lock:
            if self._index is None:
                items = []
                for sid, s in self.summaries.items():
                    if s:
                        when = self._session_time(sid)
                        items.append((f"[{_stamp(when)}] Session summary: {s}", [], when, None))
                for n in self.nodes:
                    text = self._render(n)
                    if text:
                        inf = self.info[n.node_id]
                        ids = (inf.owned + [c for c in [self._context_turn(n)] if c and inf.kind != "turn"]
                               if self._eff(n) == Level.VERBATIM else inf.cited)
                        items.append((text, ids, inf.time, n))
                bm25 = _BM25([_tok(i[0]) for i in items]) if items else None
                self._index = (items, bm25, [count_tokens(i[0], self.tokenizer) for i in items])
            return self._index

    def retrieve(self, question: Question, read_budget: int) -> list[Passage]:
        items, bm25, sizes = self._items()
        if not items:
            return []
        scores = bm25.scores(_tok(question.question))
        by_node = {id(it[3]): i for i, it in enumerate(items) if it[3] is not None}
        ranked = sorted(range(len(items)), key=lambda i: -scores[i])
        picked: list[int] = []
        chosen: set[int] = set()
        total = 0

        def take(i: int, limit: int) -> bool:
            nonlocal total
            if i in chosen or total + sizes[i] > limit:
                return False
            picked.append(i)
            chosen.add(i)
            total += sizes[i]
            node = items[i][3]
            if node is not None and node.superseded_by is not None:      # pull in the current version
                j = by_node.get(id(node.chain()[-1]))
                if j is not None and j not in chosen and total + sizes[j] <= limit:
                    picked.append(j)
                    chosen.add(j)
                    total += sizes[j]
            return True

        def fill(limit: int) -> None:
            for i in ranked:
                if scores[i] <= 0 and picked:
                    break
                take(i, limit)

        # 1. best matches up to 70% of the budget; 2. facts sharing a picked fact's entity and
        # attribute (list questions); 3. top up with the next best matches.
        fill(int(read_budget * 0.7))
        family: dict[tuple[str, str], list[int]] = {}
        for i, it in enumerate(items):
            node = it[3]
            if node is not None and self.info[node.node_id].kind != "turn":
                family.setdefault((node.key[0], node.key[1].split("#")[0]), []).append(i)
        for i in list(picked):
            node = items[i][3]
            if node is None or self.info[node.node_id].kind == "turn":
                continue
            added = 0
            for j in sorted(family.get((node.key[0], node.key[1].split("#")[0]), []), key=lambda j: -scores[j]):
                if added >= SIBLINGS:
                    break
                added += take(j, read_budget)
        fill(read_budget)
        picked.sort(key=lambda i: (items[i][2] or datetime.min, i))
        return [Passage(text=items[i][0], source_ids=list(items[i][1]), score=float(scores[i])) for i in picked]


class LadderMemSummariesOnly(GraphMemory):
    """Ablation: keep only the session summaries (the top layer)."""
    name = "laddermem_summaries"
    summaries_only = True


class LadderMemNoLadder(GraphMemory):
    """Ablation: no short-triple level; a fact is kept with its turns or not at all."""
    name = "laddermem_noladder"
    ladder = False


class LadderMemNoChain(GraphMemory):
    """Ablation: forgetting ignores the chain-safe rule."""
    name = "laddermem_nochain"
    chain_safe = False


class LadderMemRandomScore(GraphMemory):
    """Ablation: random keep scores in place of the heuristic."""
    name = "laddermem_random"
    random_scores = True


class RAGWithSummaries(GraphMemory):
    """Baseline: the same session summaries plus raw turn-and-reply chunks, no facts; under a
    budget the oldest chunks go first, then the oldest summaries. Tests whether LadderMem's fact
    graph adds anything over summaries + RAG."""
    name = "rag_summaries"
    no_facts = True


class LadderMemNoLinks(GraphMemory):
    """Ablation: no version links at all (no "later replaced" notes, no pulling in the current
    version, nothing for the chain-safe rule to act on). Tests the version chains themselves."""
    name = "laddermem_nolinks"
    no_links = True


class LadderMemVerified(GraphMemory):
    """LadderMem with verified version links: the chain-safe rule acts only on links the LLM
    confirmed as real replacements."""
    name = "laddermem_verified"
    verify_links = True


class LadderMemVerifiedNoChain(GraphMemory):
    """The same verified links, without the chain-safe rule (isolates the rule's effect)."""
    name = "laddermem_verified_nochain"
    verify_links = True
    chain_safe = False
