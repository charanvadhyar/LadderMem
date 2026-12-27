"""Answer metrics that need no judge, plus the stale-fact rates.

F1 and exact match follow the SQuAD normalisation (lowercase, strip punctuation and articles).
LoCoMo's own script adds stemming, so absolute F1 can differ slightly from published tables;
use the same function for every system.
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the|and)\b")
_PUNCT = str.maketrans("", "", string.punctuation)

UNANSWERABLE_CUES = ("not mentioned", "no information", "not discussed", "don't know", "do not know",
                     "unknown", "cannot be determined", "can't be determined", "not specified", "never mentioned")


def normalize(s: str) -> str:
    s = str(s).lower().translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def bleu1(pred: str, gold: str) -> float:
    """Unigram BLEU with brevity penalty."""
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return 0.0
    clipped = sum((Counter(p) & Counter(g)).values())
    precision = clipped / len(p)
    bp = 1.0 if len(p) > len(g) else math.exp(1 - len(g) / len(p))
    return bp * precision


def says_unanswerable(pred: str) -> bool:
    low = pred.lower()
    return any(cue in low for cue in UNANSWERABLE_CUES)


def stale_answer(pred: str, current: str, superseded: list[str]) -> bool:
    """True if the answer names a superseded value and not the current one."""
    np_ = normalize(pred)
    has_old = any(normalize(v) and normalize(v) in np_ for v in superseded)
    has_new = bool(normalize(current)) and normalize(current) in np_
    return has_old and not has_new


def stale_contamination(context: str, superseded: list[str]) -> bool:
    """True if any superseded value appears in the context handed to the reader."""
    nc = normalize(context)
    return any(normalize(v) and normalize(v) in nc for v in superseded)
