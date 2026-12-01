"""Condition A: the reviewers see the full diff and nothing else. No repo access, no LLM."""

from carr.schema import ContextBundle, PRInput
from carr.tokens import count_tokens


def build_diff_only(pr: PRInput) -> ContextBundle:
    draft = ContextBundle(condition="A", diff=pr.diff, token_count=0)
    return draft.model_copy(update={"token_count": count_tokens(draft.render())})
