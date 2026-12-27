from laddermem.eval import bleu1, exact_match, f1, normalize, stale_answer, stale_contamination
from laddermem.eval.metrics import says_unanswerable


def test_normalize_and_em():
    assert normalize("The Zoho, Inc.!") == "zoho inc"
    assert exact_match("the Zoho", "Zoho") == 1.0


def test_f1_partial():
    assert f1("works at Zoho", "Zoho") == 0.5
    assert f1("", "") == 1.0
    assert f1("Infosys", "Zoho") == 0.0


def test_bleu1_brevity_penalty():
    assert bleu1("Zoho", "Zoho Chennai office") < 1.0
    assert bleu1("Zoho Chennai office", "Zoho Chennai office") == 1.0


def test_stale_rates():
    assert stale_answer("You work at Infosys", current="Zoho", superseded=["Infosys"])
    assert not stale_answer("Zoho, previously Infosys", current="Zoho", superseded=["Infosys"])
    assert stale_contamination("joined Infosys in March", ["Infosys"])
    assert not stale_contamination("joined Zoho", ["Infosys"])


def test_unanswerable_cues():
    assert says_unanswerable("Not mentioned")
    assert not says_unanswerable("7 May 2023")


def test_claude_request_shape_and_temperature_rule():
    from laddermem.llm.client import ChatClient
    c = ChatClient(model="claude-sonnet-5-5", provider="anthropic")
    url, body, headers = c._request([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}], 16)
    assert url == "https://api.anthropic.com/v1/messages" and "temperature" not in body
    assert body["system"] == "s" and body["messages"] == [{"role": "user", "content": "q"}]
    assert headers["anthropic-version"] == "2023-06-01"
    old = ChatClient(model="claude-haiku-4-5", provider="anthropic")
    assert old._request([{"role": "user", "content": "q"}], 8)[1]["temperature"] == 0.0
    text, pin, pout = c._parse({"content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": " 7 May "}],
                                "usage": {"input_tokens": 3, "output_tokens": 2}})
    assert (text, pin, pout) == ("7 May", 3, 2)
