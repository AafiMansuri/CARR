"""One fixed tokenizer for budgets and context sizes, independent of the reviewer model.

o200k_base is a *ruler*: B and C budgets mean the same amount of text for every model.
Billing uses each provider's own reported counts (see llm/client.py), not this.
"""

from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_enc().encode(text, disallowed_special=()))
