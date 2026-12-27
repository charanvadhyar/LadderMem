"""Token counting for budgets.

Uses the reader model's tokenizer when `transformers` is installed and the model name is set;
otherwise falls back to an approximation (about 1.3 tokens per whitespace word), which is
fine for tests but should not be used for reported numbers.
"""

from __future__ import annotations

import os
from functools import lru_cache


@lru_cache(maxsize=4)
def _hf_tokenizer(name: str):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name)
    except Exception:
        return None


def count_tokens(text: str, model: str | None = None) -> int:
    name = model or os.environ.get("LADDERMEM_TOKENIZER")
    if name:
        tok = _hf_tokenizer(name)
        if tok is not None:
            return len(tok.encode(text, add_special_tokens=False))
    return int(len(text.split()) * 1.3) + 1


def say_date(t) -> str:
    """Dates as the benchmarks write answers, e.g. "8 May 2023", so readers copy that form."""
    return f"{t.day} {t:%B %Y}" if t else "unknown date"
