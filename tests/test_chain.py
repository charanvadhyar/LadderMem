import pytest

from laddermem.graph import ChainViolation, FactNode, Level, can_demote, check_invariant, forget_to_budget, link_supersession
from laddermem.graph.chain import demote

COST = {Level.VERBATIM: 40, Level.FACT: 10, Level.SUMMARY: 0, Level.REMOVED: 0}


def node(nid, value, level=Level.VERBATIM, key=("user", "employer")):
    return FactNode(node_id=nid, key=key, value=value, level=level, cost=dict(COST))


def test_figure2_safe_state():
    infosys, zoho = node("a", "Infosys", Level.FACT), node("b", "Zoho", Level.VERBATIM)
    link_supersession(infosys, zoho)
    check_invariant([infosys, zoho])
    assert can_demote(zoho)            # Zoho 3 -> 2 leaves Infosys at 2: allowed


def test_figure2_blocked_then_resolved():
    infosys, zoho = node("a", "Infosys", Level.FACT), node("b", "Zoho", Level.FACT)
    link_supersession(infosys, zoho)
    assert not can_demote(zoho)        # (b) blocked: Infosys would outrank Zoho
    with pytest.raises(ChainViolation):
        demote(zoho)
    demote(infosys)                    # (c) step 1
    assert infosys.level == Level.SUMMARY and can_demote(zoho)
    demote(zoho)                       # (c) step 2: equal levels allowed
    check_invariant([infosys, zoho])


def test_forget_overrides_scorer_and_keeps_invariant():
    old, new = node("a", "Infosys"), node("b", "Zoho")
    link_supersession(old, new)
    other = node("c", "vegetarian", key=("user", "diet"))
    nodes = [old, new, other]
    # The scorer wrongly prefers to drop the current fact first.
    scores = {"a": 10.0, "b": 0.1, "c": 5.0}
    stats = forget_to_budget(nodes, budget_tokens=50, keep_score=lambda n: scores[n.node_id])
    check_invariant(nodes)
    assert stats["end_tokens"] <= 50
    assert stats["overrides"] >= 1
    assert old.level <= new.level


def test_long_chain_moves_oldest_offender_first():
    a, b, c = node("a", "TCS"), node("b", "Infosys"), node("c", "Zoho")
    link_supersession(a, b)
    link_supersession(b, c)
    nodes = [a, b, c]
    stats = forget_to_budget(nodes, budget_tokens=0, keep_score=lambda n: {"a": 9, "b": 9, "c": 0}[n.node_id])
    check_invariant(nodes)
    assert stats["end_tokens"] == 0


def test_cannot_supersede_across_keys():
    with pytest.raises(ValueError):
        link_supersession(node("a", "x"), node("b", "y", key=("user", "city")))
