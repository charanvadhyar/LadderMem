"""LLM-as-judge for answer correctness.

This prompt is our own, not LongMemEval's official one (which runs on GPT-4o). Validate it on
about 200 hand-labelled answers before reporting judge accuracy, and report agreement.
"""

from __future__ import annotations

from ..data.schema import Question
from ..llm.client import ChatClient
from .metrics import says_unanswerable

JUDGE_PROMPT = """You are grading an answer to a question about a past conversation.

Question: {question}
Gold answer: {gold}
Model answer: {pred}

{rule}
Reply with exactly one word: CORRECT or WRONG."""

RULE_ANSWERABLE = ("The model answer is CORRECT if it contains the key information of the gold answer, "
                   "even if worded differently or with extra detail. Dates may be in any format. "
                   "It is WRONG if it is missing the key information or contradicts the gold answer.")
RULE_UNANSWERABLE = ("The question cannot be answered from the conversation. The model answer is CORRECT only "
                     "if it says the information is not available; it is WRONG if it gives a specific answer.")
RULE_UPDATE = (RULE_ANSWERABLE + " The fact changed over time: an answer that gives an older value instead of "
               "the current one is WRONG.")


def judge(client: ChatClient, q: Question, pred: str) -> bool:
    # Settled by rule, not by the model: an abstention ("Not mentioned") on a question that has an
    # answer is wrong. A weak judge (Qwen3-8B, Dec 2026) marked most such abstentions CORRECT.
    if not q.unanswerable and says_unanswerable(pred):
        return False
    if q.unanswerable:
        rule, gold = RULE_UNANSWERABLE, "(not answerable)"
    elif q.qtype == "knowledge-update":
        rule, gold = RULE_UPDATE, q.answer
    else:
        rule, gold = RULE_ANSWERABLE, q.answer
    reply = client.chat([{"role": "user", "content": JUDGE_PROMPT.format(
        question=q.question, gold=gold, pred=pred, rule=rule)}], max_tokens=4)
    return reply.strip().upper().startswith("CORRECT")
