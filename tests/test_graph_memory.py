"""LadderMem graph: extraction parsing, supersession, chain-safe forgetting, caching, retrieval."""

import json
import re

from laddermem.data import load_locomo
from laddermem.eval.runner import run
from laddermem.graph.chain import check_invariant
from laddermem.graph.extract import parse
from laddermem.memory import GraphMemory
from test_loaders_and_runner import LOCOMO, FakeReader


class FakeExtractor:
    """Returns facts by spotting company names, like a perfect extractor would."""
    model = "fake-extractor"

    def __init__(self):
        self.calls = 0

    def chat_many(self, batch, max_tokens=None, on_result=None):
        out = []
        for msgs in batch:
            self.calls += 1
            text = msgs[0]["content"]
            turns = dict(re.findall(r"\[(D\d+:\d+)\] Asha: (.*)", text))
            facts = []
            for tid, line in turns.items():
                for company in ("Infosys", "Zoho"):
                    if company in line:
                        facts.append({"entity": "Asha", "attribute": "employer", "value": company,
                                      "kind": "state", "turns": [tid]})
            out.append("```json\n" + json.dumps({"facts": facts, "summary": "Asha talked about work."}) + "\n```")
        return out

    def usage(self):
        return {"calls": self.calls}


def _built():
    ep = load_locomo_tmp()
    mem = GraphMemory(client=FakeExtractor())
    for t in ep.turns:
        mem.write(t)
    mem.finish(); mem.prepare()
    return mem, ep


def load_locomo_tmp(tmp=[]):
    import tempfile, pathlib
    p = pathlib.Path(tempfile.mkdtemp()) / "l.json"
    p.write_text(json.dumps(LOCOMO))
    return load_locomo(p)[0]


def test_parse_tolerates_fences_and_bad_turn_ids():
    ex = parse('noise ```json\n{"facts":[{"entity":"A","attribute":"x","value":"1","turns":["D1:1","zz"]}],'
               '"summary":"s"}\n```', "S1", {"D1:1"})
    assert ex.ok and ex.facts[0].turns == ["D1:1"] and ex.summary == "s"
    assert not parse("no json here", "S1", set()).ok


def test_supersession_and_retrieval_show_current_value():
    mem, ep = _built()
    facts = [n for n in mem.nodes if mem.info[n.node_id].kind == "state"]
    assert len(facts) == 2 and mem.stats["supersessions"] == 1
    old, new = facts
    assert old.superseded_by is new and old.key == ("asha", "works_at")     # synonym normalised
    text = "\n".join(p.text for p in mem.retrieve(ep.questions[0], 2000))
    assert "Zoho" in text and "later replaced: Zoho" in text
    assert mem.stats["turn_nodes"] == 2                                       # Ravi's two turns, each after an owned turn


def test_forgetting_respects_chain_safe_rule_and_budget():
    mem, _ = _built()
    full = mem.stored_tokens()
    for frac in (0.75, 0.5, 0.25, 0.1, 0.0):
        mem2, _ = _built()
        st = mem2.forget(int(full * frac))
        check_invariant(mem2.nodes)
        assert mem2.stored_tokens() <= max(int(full * frac), st["summary_tokens"])


def test_runner_caches_graph_build_across_budgets(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps(LOCOMO))
    eps = load_locomo(p)
    ext = FakeExtractor()
    s1 = run(GraphMemory(client=ext), eps, FakeReader(), tmp_path / "b1", cache_dir=tmp_path / "c")
    calls = ext.calls
    s2 = run(GraphMemory(client=ext), eps, FakeReader(), tmp_path / "b5", budget_frac=0.5,
             cache_dir=tmp_path / "c", concurrency=4)
    assert ext.calls == calls and s2["builds"]["cache"] == 1
    assert s1["overall"]["f1"] == 1.0 and s2["overall"]["n"] == 2
    assert list((tmp_path / "c").iterdir())[0].name.startswith("laddermem_x2_fake-extractor")


def test_extraction_replies_cached_by_prompt(tmp_path):
    ep = load_locomo_tmp()
    ext = FakeExtractor()
    for _ in range(2):
        mem = GraphMemory(client=ext, extract_cache=str(tmp_path))
        for t in ep.turns:
            mem.write(t)
        mem.finish(); mem.prepare()
    assert ext.calls == 2 and mem.stats["chunks_from_cache"] == 2     # second build sent nothing
    assert mem.stats["supersessions"] == 1


def test_compare_script_on_shared_questions(tmp_path, capsys):
    import subprocess, sys
    p = tmp_path / "l.json"
    p.write_text(json.dumps(LOCOMO))
    eps = load_locomo(p)
    from laddermem.memory import RAGMemory
    run(RAGMemory(), eps, FakeReader(), tmp_path / "res" / "rag")
    run(GraphMemory(client=FakeExtractor()), eps, FakeReader(), tmp_path / "res" / "laddermem")
    out = subprocess.run([sys.executable, "scripts/compare.py", str(tmp_path / "res"), "--systems", "rag",
                          "laddermem", "--show", "single-hop"], capture_output=True, text=True, check=True).stdout
    assert "2 questions answered by all" in out and "gold: Zoho" in out


def test_fact_date_is_parsed_and_shown():
    ex = parse('{"facts":[{"entity":"Caroline","attribute":"attended","value":"LGBTQ support group",'
               '"when":"7 May 2023","kind":"event","turns":["D1:1"]}],"summary":""}', "S1", {"D1:1"})
    assert ex.facts[0].when == "7 May 2023"
    from laddermem.memory.graph_memory import NodeInfo
    assert GraphMemory._triple(NodeInfo("Caroline", "attended", "LGBTQ support group", "event", None, "S1",
                                        when="7 May 2023")).endswith("(on 7 May 2023)")


def test_fact_shows_the_reply_while_it_is_stored():
    mem, ep = _built()
    infosys = next(n for n in mem.nodes if mem.info[n.node_id].value == "Infosys")
    assert "Ravi: Nice, how is it?" in mem._render(infosys)
    reply = next(n for n in mem.nodes if mem.info[n.node_id].owned == ["D1:2"])
    from laddermem.graph.chain import Level
    reply.level = Level.REMOVED                     # once the reply is forgotten, it is not shown
    assert "Ravi" not in mem._render(infosys)


def test_sibling_facts_are_retrieved_together():
    from laddermem.data.schema import Question, Turn
    from datetime import datetime

    class Camps:
        model = "fake"
        def chat_many(self, batch, max_tokens=None, on_result=None):
            out = []
            for m in batch:
                tid = re.search(r"\[(\w+:\d+)\]", m[0]["content"]).group(1)
                place = {"s1": "beach", "s2": "mountains", "s3": "forest"}[tid.split(":")[0]]
                out.append(json.dumps({"facts": [{"entity": "Melanie", "attribute": "camped_at", "value": place,
                                                  "kind": "event", "turns": [tid]}], "summary": ""}))
            return out

    mem = GraphMemory(client=Camps())
    for k, (sid, text) in enumerate([("s1", "We camped by the sea, lovely"), ("s2", "Up in the hills this time"),
                                     ("s3", "Among tall trees, so quiet")]):
        mem.write(Turn(f"{sid}:0", sid, "Melanie", text, datetime(2023, 5 + k, 1)))
    mem.finish(); mem.prepare()
    text = " ".join(p.text for p in mem.retrieve(Question("q", "Where has Melanie camped by the sea?", "x", "multi-hop"), 2000))
    assert all(p in text for p in ("beach", "mountains", "forest"))


def test_summaries_count_against_the_budget():
    mem, _ = _built()
    mem.summaries = {sid: "word " * 200 for sid in mem.summaries}     # summaries far over a small budget
    st = mem.forget(150)
    check_invariant(mem.nodes)
    assert st["met_budget"] and mem.stored_tokens() <= 150 and st["summaries_dropped"] >= 1
    first = min(mem.sessions, key=mem._session_time)
    assert mem.summaries[first] == ""                                 # oldest session went first


def _built_as(cls):
    ep = load_locomo_tmp()
    mem = cls(client=FakeExtractor())
    for t in ep.turns:
        mem.write(t)
    mem.finish(); mem.prepare()
    return mem, ep


def test_ablation_variants():
    from laddermem.graph.chain import Level
    from laddermem.memory import (LadderMemNoChain, LadderMemNoLadder, LadderMemRandomScore,
                                  LadderMemSummariesOnly)
    full = _built()[0].stored_tokens()
    s_only, _ = _built_as(LadderMemSummariesOnly)
    assert s_only.stored_tokens() == s_only.summary_tokens()
    assert all(p.text.split("] ", 1)[1].startswith("Session summary") for p in s_only.retrieve(_built()[1].questions[0], 2000))
    for cls in (LadderMemNoLadder, LadderMemNoChain, LadderMemRandomScore):
        m, _ = _built_as(cls)
        st = m.forget(full // 3)
        assert st["met_budget"], cls.__name__
        if cls is not LadderMemNoChain:
            check_invariant(m.nodes)
    nl, _ = _built_as(LadderMemNoLadder)
    nl.forget(full // 2)
    for n in nl.nodes:                                    # never shown as a bare triple
        text = nl._render(n)
        if text and nl.info[n.node_id].kind != "turn" and nl.info[n.node_id].owned:
            assert "\n" in text
    assert _built_as(LadderMemNoChain)[0].cache_tag == _built()[0].cache_tag   # variants share builds


def test_rag_with_summaries_keeps_no_facts_and_drops_oldest_chunks():
    from laddermem.memory import RAGWithSummaries
    m, ep = _built_as(RAGWithSummaries)
    assert all(m.info[n.node_id].kind == "turn" for n in m.nodes)
    assert m.cache_tag == _built()[0].cache_tag
    newest = max(m.nodes, key=lambda n: m.info[n.node_id].time)
    st = m.forget(m.summary_tokens() + newest.tokens())      # room for exactly the newest chunk
    assert st["met_budget"]
    from laddermem.graph.chain import Level
    kept = [n for n in m.nodes if n.level == Level.VERBATIM]
    gone = [n for n in m.nodes if n.level < Level.VERBATIM]
    assert kept and gone and max(m.info[n.node_id].time for n in gone) <= min(m.info[n.node_id].time for n in kept)


def test_oversized_turn_is_split_but_normal_turns_are_not():
    from laddermem.data.schema import Turn
    from datetime import datetime
    mem = GraphMemory(client=None)
    long = Turn("s1:0", "s1", "assistant", "word " * 20000, datetime(2023, 1, 1))
    short = Turn("s1:1", "s1", "user", "word " * 7000, datetime(2023, 1, 1))
    for t in (long, short):
        mem.write(t)
    pieces = mem._pieces(long)
    assert len(pieces) > 1 and all(p.turn_id == "s1:0" for p in pieces)
    assert mem._pieces(short) == [short]          # longer than a chunk, still not split
    assert all(sum(len(t.text.split()) for t in c) * 1.3 <= 13000 for c in mem._chunks(["s1:0", "s1:1"]))


def test_b3_only_single_valued_attributes_chain_and_placeholders_are_dropped():
    from laddermem.data.schema import Turn
    from datetime import datetime

    class Plans:
        model = "fake"
        def chat_many(self, batch, max_tokens=None, on_result=None):
            out = []
            for i, m in enumerate(batch):
                tid = re.search(r"\[(\w+:\d+)\]", m[0]["content"]).group(1)
                facts = [{"entity": "user", "attribute": "plans_to", "value": f"plan {i}", "kind": "state", "turns": [tid]},
                         {"entity": "user", "attribute": "favorite_food", "value": "not mentioned", "kind": "state", "turns": [tid]},
                         {"entity": "user", "attribute": "lives_in", "value": ["Delhi", "Pune"][i], "kind": "state", "turns": [tid]}]
                out.append(json.dumps({"facts": facts, "summary": ""}))
            return out

    mem = GraphMemory(client=Plans())
    for k, sid in enumerate(("s1", "s2")):
        mem.write(Turn(f"{sid}:0", sid, "user", "hello", datetime(2023, 1 + k, 1)))
    mem.finish(); mem.prepare()
    assert mem.stats["supersessions"] == 1                     # only lives_in: Delhi -> Pune
    assert mem.stats["placeholders_skipped"] == 2
    assert not any(mem.info[n.node_id].value == "not mentioned" for n in mem.nodes)


def test_no_links_variant_removes_every_version_link():
    from laddermem.memory import LadderMemNoLinks
    m, ep = _built_as(LadderMemNoLinks)
    assert all(n.superseded_by is None and n.supersedes is None for n in m.nodes)
    text = "\n".join(p.text for p in m.retrieve(ep.questions[0], 2000))
    assert "later replaced" not in text and "Zoho" in text and "Infosys" in text


def test_verified_links_keep_only_replacements(tmp_path):
    from laddermem.data.schema import Turn
    from datetime import datetime
    from laddermem.memory import LadderMemVerified

    class Both:
        model = "fake"
        verify_calls = 0
        def chat_many(self, batch, max_tokens=None, on_result=None):
            out = []
            for m in batch:
                text = m[0]["content"]
                if text.startswith("Two facts"):
                    Both.verify_calls += 1
                    out.append("REPLACES" if "lens" in text else "BOTH")
                    continue
                tid = re.search(r"\[(\w+:\d+)\]", text).group(1)
                k = int(tid[1])
                facts = [{"entity": "user", "attribute": "bought", "value": ["14mm lens", "70-200mm lens"][k - 1],
                          "kind": "event", "turns": [tid]},
                         {"entity": "user", "attribute": "plans_to", "value": f"plan {k}", "kind": "state", "turns": [tid]}]
                out.append(json.dumps({"facts": facts, "summary": ""}))
            return out

    def build():
        mem = LadderMemVerified(client=Both(), extract_cache=str(tmp_path))
        for k, sid in enumerate(("s1", "s2")):
            mem.write(Turn(f"{sid}:0", sid, "user", "hello", datetime(2023, 1 + k, 1)))
        mem.finish(); mem.prepare()
        return mem

    mem = build()
    assert mem.stats["candidate_links"] == 2 and mem.stats["verdicts"]["REPLACES"] == 1
    assert mem.stats["supersessions"] == 1                     # the lens, not the two plans
    old = next(n for n in mem.nodes if mem.info[n.node_id].value == "14mm lens")
    assert mem.info[old.superseded_by.node_id].value == "70-200mm lens"
    calls = Both.verify_calls
    build()
    assert Both.verify_calls == calls                          # verification replies were cached
    assert mem.build_tag.endswith("_b3v1")


def test_variant_built_first_does_not_change_the_shared_cache(tmp_path):
    """Regression: rag_summaries built first used to save its stripped graph, and laddermem
    then loaded a graph with no facts (FactConsolidation pilot, 29 Dec 2026)."""
    from laddermem.memory import RAGWithSummaries
    p = tmp_path / "l.json"
    p.write_text(json.dumps(LOCOMO))
    eps = load_locomo(p)
    ext = FakeExtractor()
    run(RAGWithSummaries(client=ext), eps, FakeReader(), tmp_path / "rs", cache_dir=tmp_path / "c")
    mem = GraphMemory(client=ext)
    s = run(mem, eps, FakeReader(), tmp_path / "lm", cache_dir=tmp_path / "c")
    assert s["builds"]["cache"] == 1                                  # it did reuse the cache
    assert any(mem.info[n.node_id].kind == "state" for n in mem.nodes)  # and the facts are there
