"""LLM client tests with a fake OpenAI client: no network, no cost."""

import json

import pytest
from pydantic import BaseModel

from carr.llm.client import BudgetExceeded, LLMClient, LLMError
from carr.llm.schema_utils import strict_json_schema
from carr.schema import IssueDraft


class IssueList(BaseModel):
    issues: list[IssueDraft]


class _Resp:
    def __init__(self, d):
        self._d = d

    def model_dump(self):
        return self._d


def _raw(content, cost=0.01, finish="stop", tool_calls=None):
    return {"provider": "SiliconFlow",
            "choices": [{"finish_reason": finish,
                         "message": {"content": content, "tool_calls": tool_calls}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": cost}}


class FakeOpenAI:
    """Returns queued responses; records every request body it receives."""

    def __init__(self, responses):
        self.queue = list(responses)
        self.requests = []
        self.chat = self
        self.completions = self

    def create(self, **body):
        self.requests.append(body)
        return _Resp(self.queue.pop(0))


@pytest.fixture
def make_client(tmp_path):
    def _make(responses, budget=100.0):
        fake = FakeOpenAI(responses)
        c = LLMClient(budget_usd=budget, cache_dir=tmp_path / "cache",
                      ledger_path=tmp_path / "ledger.jsonl", openai_client=fake)
        return c, fake
    return _make


MSG = [{"role": "user", "content": "hi"}]


def test_second_identical_call_is_cached_and_free(make_client):
    c, fake = make_client([_raw("hello")])
    a = c.call("deepseek-v3.1", MSG, run_id="r1")
    b = c.call("deepseek-v3.1", MSG, run_id="r1")
    assert len(fake.requests) == 1 and not a.cached and b.cached
    assert b.content == "hello" and c.spent == pytest.approx(0.01)


def test_run_id_changes_key(make_client):
    c, fake = make_client([_raw("one"), _raw("two")])
    c.call("deepseek-v3.1", MSG, run_id="rep1")
    c.call("deepseek-v3.1", MSG, run_id="rep2")
    assert len(fake.requests) == 2  # repeats are real new samples


def test_request_has_pinned_provider_and_reasoning(make_client):
    c, fake = make_client([_raw("x")])
    c.call("deepseek-v3.1", MSG, run_id="r")
    extra = fake.requests[0]["extra_body"]
    assert extra["provider"] == {"order": ["SiliconFlow"], "allow_fallbacks": False}
    assert extra["reasoning"] == {"enabled": False}


def test_schema_parsed_and_invalid_json_retried_not_cached(make_client):
    good = json.dumps({"issues": [{"file": "a.py", "start_line": 3, "end_line": None,
                                   "description": "d", "evidence": "e"}]})
    c, fake = make_client([_raw("not json"), _raw(good)])
    r = c.call("deepseek-v3.1", MSG, run_id="r", schema=IssueList)
    assert r.parsed.issues[0].start_line == 3
    assert len(fake.requests) == 2
    assert c.spent == pytest.approx(0.02)  # the failed attempt was still paid for


def test_json_in_markdown_fence_is_accepted(make_client):
    fenced = '```json\n{"issues": []}\n```'
    c, fake = make_client([_raw(fenced)])
    assert c.call("deepseek-v3.1", MSG, run_id="r", schema=IssueList).parsed.issues == []
    assert len(fake.requests) == 1


def test_truncated_response_raises_after_retries(make_client):
    c, _ = make_client([_raw("x", finish="length")] * 3)
    with pytest.raises(LLMError):
        c.call("deepseek-v3.1", MSG, run_id="r")


def test_budget_guard_blocks_live_calls_but_not_cache(make_client):
    c, fake = make_client([_raw("first", cost=0.6)], budget=0.5)
    c.call("deepseek-v3.1", MSG, run_id="r")          # allowed: spent 0 < 0.5 before the call
    assert c.call("deepseek-v3.1", MSG, run_id="r").cached  # cache still works over budget
    with pytest.raises(BudgetExceeded):
        c.call("deepseek-v3.1", MSG, run_id="other")


def test_spend_survives_restart(make_client, tmp_path):
    c, _ = make_client([_raw("x", cost=0.25)])
    c.call("deepseek-v3.1", MSG, run_id="r")
    c2 = LLMClient(cache_dir=tmp_path / "cache", ledger_path=tmp_path / "ledger.jsonl",
                   openai_client=FakeOpenAI([]))
    assert c2.spent == pytest.approx(0.25)


def test_strict_schema_makes_optional_required_nullable():
    s = strict_json_schema(IssueList)["schema"]
    draft = s["$defs"]["IssueDraft"]
    assert set(draft["required"]) == {"file", "start_line", "end_line", "description", "evidence"}
    assert draft["additionalProperties"] is False
    assert {"type": "null"} in draft["properties"]["end_line"]["anyOf"]
    assert "default" not in draft["properties"]["end_line"]
