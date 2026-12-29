"""Loader and runner tests on tiny synthetic files in the real formats, so they run offline."""

import json

from laddermem.data import load_locomo, load_longmemeval
from laddermem.eval.runner import run
from laddermem.memory import FullContextMemory, RAGMemory

LOCOMO = [{
    "sample_id": "conv-x",
    "conversation": {
        "speaker_a": "Asha", "speaker_b": "Ravi",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [
            {"speaker": "Asha", "dia_id": "D1:1", "text": "I work at Infosys in Chennai."},
            {"speaker": "Ravi", "dia_id": "D1:2", "text": "Nice, how is it?"},
        ],
        "session_2_date_time": "10:00 am on 2 August, 2023",
        "session_2": [
            {"speaker": "Asha", "dia_id": "D2:1", "text": "I just joined Zoho!",
             "blip_caption": "a photo of an office"},
            {"speaker": "Ravi", "dia_id": "D2:2", "text": "Congratulations!"},
        ],
    },
    "qa": [
        {"question": "Where does Asha work now?", "answer": "Zoho", "evidence": ["D2:1"], "category": 4},
        {"question": "What is Asha's pet called?", "evidence": [], "category": 5, "adversarial_answer": "Max"},
    ],
    "observation": {}, "session_summary": {}, "event_summary": {},
}]

LME = [{
    "question_id": "q1", "question_type": "knowledge-update", "question": "Where do I work?",
    "answer": "Zoho", "question_date": "2023/09/01 (Fri) 10:00",
    "haystack_session_ids": ["s2", "s1"],
    "haystack_dates": ["2023/08/02 (Wed) 10:00", "2023/03/01 (Wed) 09:00"],
    "haystack_sessions": [
        [{"role": "user", "content": "I just joined Zoho.", "has_answer": True},
         {"role": "assistant", "content": "Congratulations!"}],
        [{"role": "user", "content": "I work at Infosys."}, {"role": "assistant", "content": "Great."}],
    ],
    "answer_session_ids": ["s2"],
}]


class FakeReader:
    """Answers with the last company named in the context, to exercise the loop without a GPU."""
    def __init__(self):
        self.calls = 0

    def chat(self, messages, max_tokens=None):
        self.calls += 1
        text = messages[-1]["content"]
        if "pet" in text:
            return "Not mentioned"
        return "Zoho" if "Zoho" in text else "Infosys"

    def usage(self):
        return {"calls": self.calls}


def test_locomo_loader(tmp_path):
    p = tmp_path / "locomo.json"
    p.write_text(json.dumps(LOCOMO))
    ep = load_locomo(p)[0]
    assert [t.turn_id for t in ep.turns] == ["D1:1", "D1:2", "D2:1", "D2:2"]
    assert ep.turns[0].timestamp.year == 2023 and ep.turns[2].timestamp.month == 8
    assert "shares an image" in ep.turns[2].text
    assert ep.questions[0].qtype == "single-hop" and ep.questions[1].unanswerable
    assert len(load_locomo(p, include_adversarial=False)[0].questions) == 1


def test_longmemeval_loader_sorts_sessions(tmp_path):
    p = tmp_path / "lme.json"
    p.write_text(json.dumps(LME))
    ep = load_longmemeval(p)[0]
    assert ep.turns[0].session_id == "s1"            # March session first
    assert ep.questions[0].evidence == ["s2:0"]
    assert ep.questions[0].asked_at.month == 9


def test_runner_end_to_end(tmp_path):
    p = tmp_path / "locomo.json"
    p.write_text(json.dumps(LOCOMO))
    eps = load_locomo(p)
    for mem in (FullContextMemory(), RAGMemory()):
        s = run(mem, eps, FakeReader(), tmp_path / mem.name, read_budget=500)
        assert s["overall"]["n"] == 2
        assert s["overall"]["f1"] == 1.0
        assert (tmp_path / mem.name / "predictions.jsonl").exists()


class CountingRAG(RAGMemory):
    """RAG that counts writes and opts into caching, standing in for an LLM-built memory."""
    name = "counting_rag"
    cacheable = True
    writes = 0

    def write(self, turn):
        CountingRAG.writes += 1
        super().write(turn)


def test_resume_skips_done_questions_and_drops_cut_line(tmp_path):
    p = tmp_path / "locomo.json"
    p.write_text(json.dumps(LOCOMO))
    eps = load_locomo(p)
    out = tmp_path / "run"
    run(FullContextMemory(), eps, FakeReader(), out, read_budget=500)
    log = out / "predictions.jsonl"
    lines = log.read_text().splitlines()
    log.write_text(lines[0] + "\n" + lines[1][:20])        # second answer cut off mid-write
    reader = FakeReader()
    s = run(FullContextMemory(), eps, reader, out, read_budget=500)
    assert reader.calls == 1                                 # only the lost question is redone
    assert s["overall"]["n"] == 2 and s["complete"]
    assert len(log.read_text().splitlines()) == 2
    reader = FakeReader()
    s = run(FullContextMemory(), eps, reader, out, read_budget=500)
    assert reader.calls == 0 and s["builds"]["skipped"] == 1
    s = run(FullContextMemory(), eps, FakeReader(), out, read_budget=500, resume=False)
    assert s["overall"]["n"] == 2


def test_build_cache_reused_across_budgets(tmp_path):
    p = tmp_path / "locomo.json"
    p.write_text(json.dumps(LOCOMO))
    eps = load_locomo(p)
    CountingRAG.writes = 0
    s1 = run(CountingRAG(), eps, FakeReader(), tmp_path / "b1", read_budget=500, cache_dir=tmp_path / "cache")
    assert CountingRAG.writes == 4 and s1["builds"]["built"] == 1
    s2 = run(CountingRAG(), eps, FakeReader(), tmp_path / "b05", budget_frac=0.5, read_budget=500,
             cache_dir=tmp_path / "cache")
    assert CountingRAG.writes == 4 and s2["builds"]["cache"] == 1   # no new writes
    assert s2["overall"]["n"] == 2


def test_baselines_forget_to_budget(tmp_path):
    from laddermem.memory import RAGRandomMemory
    p = tmp_path / "locomo.json"
    p.write_text(json.dumps(LOCOMO))
    ep = load_locomo(p)[0]
    for cls in (RAGMemory, RAGRandomMemory, FullContextMemory):
        m = cls()
        for t in ep.turns:
            m.write(t)
        m.finish()
        full = m.stored_tokens()
        m.forget(full // 2)
        assert m.stored_tokens() <= full // 2
    fifo = RAGMemory()
    for t in ep.turns:
        fifo.write(t)
    fifo.finish()
    fifo.forget(fifo.stored_tokens() // 2)
    assert all("D2:" in i for c in fifo.chunks for i in c.source_ids)     # the oldest session went first


def test_factconsolidation_loader_and_reader_note(tmp_path):
    import pandas as pd
    from laddermem.data import load_memoryagentbench
    ctx = "Here is a list of facts:\n0. Ann works for Acme.\n1. Ann works for Zeta.\n"
    rows = [{"context": ctx, "questions": ["Who employs Ann?"], "answers": [["Zeta", "Zeta Inc"]],
             "metadata": {"source": f"factconsolidation_{h}_6k"}} for h in ("sh", "mh")]
    p = tmp_path / "cr.parquet"
    pd.DataFrame(rows).to_parquet(p)
    eps = load_memoryagentbench(p)
    assert len(eps) == 1 and len(eps[0].turns) == 2 and len(eps[0].questions) == 2
    q = eps[0].questions[0]
    assert q.alt_answers == ["Zeta Inc"] and "newer" in q.reader_note
    assert eps[0].turns[1].text == "1. Ann works for Zeta."

    class Echo:
        def chat(self, messages, max_tokens=None):
            Echo.prompt = messages[0]["content"]
            return "Zeta Inc."
        def usage(self):
            return {}
    from laddermem.eval.runner import answer, score
    pred, _ = answer(Echo(), q, [])
    assert q.reader_note in Echo.prompt
    s = score(q, pred, None)
    assert s["sub_em"] == 1.0 and s["f1"] == 1.0
