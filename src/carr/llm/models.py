"""Model registry: every model CARR may call, with its locked serving settings.

Each entry pins the provider (no silent fallback to a different quantization) and the
reasoning/"thinking" setting (thinking tokens are billed as output). Code refers to models
by alias; the full spec is part of every cache key and log line.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    id: str                       # OpenRouter model id
    provider: dict | None         # OpenRouter provider routing; None = let OpenRouter choose
    reasoning: dict               # OpenRouter `reasoning` param, verified in Stage 0
    temperature: float | None = 0.0   # None = omit (reasoning models reject non-default values)
    role: str = ""


def _pin(name: str) -> dict:
    return {"order": [name], "allow_fallbacks": False}


REGISTRY: dict[str, ModelSpec] = {
    # Primary reviewer. fp8, deterministic in Stage 0 checks (roadmap Section 9).
    "deepseek-v3.1": ModelSpec("deepseek/deepseek-chat-v3.1", _pin("SiliconFlow"),
                               {"enabled": False}, role="reviewer (primary)"),
    # Second reviewer (different family), locked before Stage 5.
    "gemini-2.5-flash": ModelSpec("google/gemini-2.5-flash", _pin("Google AI Studio"),
                                  {"max_tokens": 0}, role="reviewer (second)"),
    # Judge candidate: different family from both reviewers.
    "gpt-5-mini": ModelSpec("openai/gpt-5-mini", _pin("OpenAI"), {"effort": "minimal"},
                            temperature=None, role="judge (candidate)"),
    # Same judge with a little reasoning; minimal vs low is decided during judge validation.
    "gpt-5-mini-low": ModelSpec("openai/gpt-5-mini", _pin("OpenAI"), {"effort": "low"},
                                temperature=None, role="judge (candidate)"),
    # Judge v7 candidates (Dec 2), compared on the tuning labels by scripts/judge_tune.py.
    # All OpenAI: a different family from the reviewers (DeepSeek, Gemini) and from the
    # annotators (Claude), so agreement isn't inflated by shared model bias.
    "gpt-5-mini-medium": ModelSpec("openai/gpt-5-mini", _pin("OpenAI"), {"effort": "medium"},
                                   temperature=None, role="judge v7 (candidate)"),
    "gpt-5.4-mini-medium": ModelSpec("openai/gpt-5.4-mini", _pin("OpenAI"), {"effort": "medium"},
                                     temperature=None, role="judge v7 (candidate)"),
    "gpt-5.1-low": ModelSpec("openai/gpt-5.1", _pin("OpenAI"), {"effort": "low"},
                             temperature=None, role="judge v7 (candidate)"),
    # Plumbing/debugging only. Results from this model are never reported.
    "debug": ModelSpec("deepseek/deepseek-v4-flash", None, {"enabled": False}, role="debug"),
}


def get_model(alias: str) -> ModelSpec:
    try:
        return REGISTRY[alias]
    except KeyError:
        raise KeyError(f"Unknown model alias {alias!r}; known: {sorted(REGISTRY)}") from None
