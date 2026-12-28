"""Supersession chains, the demotion ladder and the chain-safe rule.

Every fact node sits on a level of the demotion ladder:

    3 VERBATIM   exact wording kept
    2 FACT       (entity, attribute, value) triple kept
    1 SUMMARY    survives only inside its session summary
    0 REMOVED    storage freed

Versions of the same (entity, attribute) key form a chain, oldest to newest. The chain-safe
invariant is that detail never decreases from older to newer along a chain:

    level(v1) <= level(v2) <= ... <= level(current)

so a superseded value can never be stored in more detail than the value that replaced it.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from typing import Callable


class Level(IntEnum):
    REMOVED = 0
    SUMMARY = 1
    FACT = 2
    VERBATIM = 3


class ChainViolation(AssertionError):
    pass


@dataclass(eq=False)
class FactNode:
    node_id: str
    key: tuple[str, str]                  # (entity, attribute)
    value: str
    level: Level = Level.VERBATIM
    valid_from: datetime | None = None
    valid_to: datetime | None = None      # set when superseded
    supersedes: "FactNode | None" = None  # older version
    superseded_by: "FactNode | None" = None  # newer version
    cost: dict = field(default_factory=dict)  # tokens held at each level, e.g. {VERBATIM: 40, FACT: 12, SUMMARY: 0}

    @property
    def is_head(self) -> bool:
        return self.superseded_by is None

    def tokens(self) -> int:
        return int(self.cost.get(self.level, 0))

    def chain(self) -> list["FactNode"]:
        """All versions of this key, oldest first."""
        n = self
        while n.supersedes is not None:
            n = n.supersedes
        out = []
        while n is not None:
            out.append(n)
            n = n.superseded_by
        return out


def link_supersession(old: FactNode, new: FactNode, when: datetime | None = None) -> None:
    """Record that `new` replaces `old` for the same key. The old node is kept as history."""
    if old.key != new.key:
        raise ValueError(f"cannot supersede across keys: {old.key} vs {new.key}")
    if old.superseded_by is not None:
        raise ValueError(f"{old.node_id} is already superseded")
    old.superseded_by, new.supersedes = new, old
    old.valid_to = when or new.valid_from


def can_demote(node: FactNode) -> bool:
    """A node may drop one level only if its predecessor is already at or below the new level."""
    if node.level == Level.REMOVED:
        return False
    prev = node.supersedes
    return prev is None or prev.level <= node.level - 1


def _blocker(node: FactNode) -> FactNode | None:
    """The newest older version that holds more detail than `node` would after one step down."""
    target = node.level - 1
    n = node.supersedes
    while n is not None:
        if n.level > target:
            blocker = n
            # keep walking back: the oldest offender must move first for it to be legal
            m = n.supersedes
            while m is not None and m.level > target:
                blocker = m
                m = m.supersedes
            return blocker
        n = n.supersedes
    return None


def demote(node: FactNode) -> int:
    """Move a node one level down. Returns tokens freed. Raises if the move breaks the invariant."""
    if not can_demote(node):
        raise ChainViolation(f"demoting {node.node_id} would leave an older version above it")
    before = node.tokens()
    node.level = Level(node.level - 1)
    return before - node.tokens()


def check_invariant(nodes: list[FactNode]) -> None:
    """Raise ChainViolation if any chain has an older version above a newer one."""
    seen = set()
    for n in nodes:
        if id(n) in seen:
            continue
        chain = n.chain()
        seen.update(id(c) for c in chain)
        for a, b in zip(chain, chain[1:]):
            if a.level > b.level:
                raise ChainViolation(f"{a.node_id} (level {a.level}) is above {b.node_id} (level {b.level})")


def forget_to_budget(nodes: list[FactNode], budget_tokens: int,
                     keep_score: Callable[[FactNode], float], chain_safe: bool = True) -> dict:
    """Demote nodes, lowest keep-score per token first, until storage fits the budget.

    When the chosen node cannot move because an older version would end up above it, the
    older version is demoted instead and the chosen node is retried later (chain_safe=False turns
    the rule off, for the ablation: every node moves on its own score). Returns counts of
    moves and of overrides (how often the chain-safe rule changed the scorer's choice).
    """
    used = sum(n.tokens() for n in nodes)
    stats = {"start_tokens": used, "moves": 0, "overrides": 0}

    def priority(n: FactNode) -> float:
        return keep_score(n) / max(n.tokens(), 1)

    heap = [(priority(n), i, n) for i, n in enumerate(nodes) if n.level > Level.REMOVED]
    heapq.heapify(heap)
    counter = len(nodes)
    while used > budget_tokens and heap:
        _, _, node = heapq.heappop(heap)
        if node.level == Level.REMOVED:
            continue
        if not chain_safe:
            before = node.tokens()
            node.level = Level(node.level - 1)
            used -= before - node.tokens()
            stats["moves"] += 1
            if node.level > Level.REMOVED:
                counter += 1
                heapq.heappush(heap, (priority(node), counter, node))
        elif can_demote(node):
            used -= demote(node)
            stats["moves"] += 1
            if node.level > Level.REMOVED:
                counter += 1
                heapq.heappush(heap, (priority(node), counter, node))
        else:
            blocker = _blocker(node)
            if blocker is None or not can_demote(blocker):
                continue  # cannot happen if the invariant held before; skip defensively
            used -= demote(blocker)
            stats["moves"] += 1
            stats["overrides"] += 1
            counter += 1
            heapq.heappush(heap, (priority(node), counter, node))
    stats["end_tokens"] = used
    return stats
