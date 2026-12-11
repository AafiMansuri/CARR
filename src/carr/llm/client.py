"""The single gateway for every LLM call in CARR.

    client = LLMClient()
    r = client.call("deepseek-v3.1", messages, run_id="dev-A-r1", schema=IssueList,
                    tags={"task_id": "...", "node": "correctness"})

What every call goes through, in order:
  1. Build the request body from the model registry (pinned provider, reasoning setting).
  2. Cache lookup. Key = hash(CACHE_VERSION, request body, run_id). Everything that can
     change the output is in the body; run_id makes repeats real new samples.
  3. Budget guard: refuse a *live* call once cumulative real spend reaches the cap.
  4. Call OpenRouter. The SDK retries network errors, 429s and 5xx with backoff.
  5. Validate: an error payload, a truncated reply, or JSON that fails the Pydantic schema
     is retried (up to VALIDATION_RETRIES) and never cached. We still pay for it, so its
     cost goes in the ledger.
  6. Cache the raw response, log the call, return an LLMResult.

Tags (task_id, node, condition...) are logged but NOT in the cache key: they don't
change what the model sees, so identical requests share one cached answer.
"""

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import diskcache
from dotenv import load_dotenv
from langsmith import traceable
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from carr.llm.models import ModelSpec, get_model
from carr.llm.schema_utils import strict_json_schema
from carr.tracing import llm_inputs, llm_outputs

CACHE_VERSION = 1  # bump only if the request-building logic changes meaning
CACHE_DIR = Path(".cache/llm")
LEDGER_PATH = Path(".cache/llm_ledger.jsonl")  # every call; source of truth for spend
DEFAULT_BUDGET_USD = 100.0
VALIDATION_RETRIES = 2


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMResult:
    model: str
    content: str | None
    tool_calls: list[dict]          # OpenAI format: {id, type, function: {name, arguments}}
    parsed: BaseModel | None        # set when a schema was given
    message: dict                   # assistant message, ready to append to a conversation
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float                 # original cost, even when served from cache
    provider: str | None
    latency_s: float
    cached: bool
    key: str


def _build_body(spec: ModelSpec, messages: list[dict], tools: list[dict] | None,
                schema: type[BaseModel] | None, max_tokens: int | None,
                temperature: float | None) -> dict[str, Any]:
    body: dict[str, Any] = {"model": spec.id, "messages": messages}
    temp = spec.temperature if temperature is None else temperature
    if temp is not None:
        body["temperature"] = temp
    if tools:
        body["tools"] = tools
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": strict_json_schema(schema)}
    if max_tokens:
        body["max_tokens"] = max_tokens
    extra = {"reasoning": spec.reasoning, "usage": {"include": True}}
    if spec.provider:
        extra["provider"] = spec.provider
    body["extra_body"] = extra
    return body


_FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n?\s*```\s*$", re.S)


def strip_fences(text: str) -> str:
    """Some providers ignore strict JSON mode and wrap JSON in a markdown code fence."""
    m = _FENCE.match(text)
    return m.group(1) if m else text


def cache_key(body: dict, run_id: str) -> str:
    blob = json.dumps({"v": CACHE_VERSION, "body": body, "run_id": run_id},
                      sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class LLMClient:
    def __init__(self, budget_usd: float | None = None, cache_dir: Path = CACHE_DIR,
                 ledger_path: Path = LEDGER_PATH, run_log: Path | None = None,
                 openai_client: Any = None):
        load_dotenv()
        self._client = openai_client or OpenAI(
            base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
            max_retries=4, timeout=300)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache = diskcache.Cache(str(cache_dir))
        self._ledger = ledger_path
        self._run_log = run_log
        self._lock = threading.Lock()
        self.budget = budget_usd if budget_usd is not None else float(
            os.environ.get("CARR_BUDGET_USD", DEFAULT_BUDGET_USD))
        self._spent = self._load_spent()

    # ------------------------------------------------------------------ spend
    def _load_spent(self) -> float:
        if not self._ledger.exists():
            return 0.0
        with open(self._ledger) as f:
            return sum(r["cost_usd"] for r in map(json.loads, f) if not r["cached"])

    @property
    def spent(self) -> float:
        return self._spent

    # ------------------------------------------------------------------ main entry
    def call(self, model: str, messages: list[dict], *, run_id: str,
             tools: list[dict] | None = None, schema: type[BaseModel] | None = None,
             max_tokens: int | None = None, temperature: float | None = None,
             tags: dict | None = None) -> LLMResult:
        # LangSmith span (no-op unless tracing is on; see carr/tracing.py). Named after the
        # calling node so the trace reads "llm correctness", "llm retrieve", ...
        meta = {"ls_provider": "openrouter", "ls_model_name": model, "run_id": run_id, **(tags or {})}
        return self._traced_call(model, messages, run_id=run_id, tools=tools, schema=schema,
                                 max_tokens=max_tokens, temperature=temperature, tags=tags,
                                 langsmith_extra={"name": f"llm {(tags or {}).get('node', model)}",
                                                  "metadata": meta})

    @traceable(run_type="llm", process_inputs=llm_inputs, process_outputs=llm_outputs)
    def _traced_call(self, model: str, messages: list[dict], *, run_id: str,
                     tools: list[dict] | None, schema: type[BaseModel] | None,
                     max_tokens: int | None, temperature: float | None,
                     tags: dict | None) -> LLMResult:
        spec = get_model(model)
        body = _build_body(spec, messages, tools, schema, max_tokens, temperature)
        key = cache_key(body, run_id)

        hit = self._cache.get(key)
        if hit is not None:
            result = self._to_result(spec, hit["raw"], schema, key, cached=True,
                                     latency=hit["latency_s"])
            self._log(result, run_id, tags, valid=True)
            return result

        last_err: Exception | None = None
        for _ in range(1 + VALIDATION_RETRIES):
            with self._lock:
                if self._spent >= self.budget:
                    raise BudgetExceeded(f"Spent ${self._spent:.2f} of ${self.budget:.2f} cap")
            t0 = time.time()
            raw = self._client.chat.completions.create(**body).model_dump()
            latency = time.time() - t0
            try:
                result = self._to_result(spec, raw, schema, key, cached=False, latency=latency)
            except (LLMError, ValidationError, json.JSONDecodeError) as e:
                last_err = e
                self._log_raw_failure(spec, raw, run_id, tags, key, latency, e)
                continue
            self._cache.set(key, {"raw": raw, "latency_s": latency})
            self._log(result, run_id, tags, valid=True)
            return result
        raise LLMError(f"{model}: no valid response after {1 + VALIDATION_RETRIES} attempts: {last_err}")

    # ------------------------------------------------------------------ parsing
    @staticmethod
    def _usage(raw: dict) -> tuple[int, int, int, float]:
        u = raw.get("usage") or {}
        details = u.get("completion_tokens_details") or {}
        return (u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0,
                details.get("reasoning_tokens") or 0, float(u.get("cost") or 0.0))

    def _to_result(self, spec: ModelSpec, raw: dict, schema, key: str, *, cached: bool,
                   latency: float) -> LLMResult:
        if raw.get("error") or not raw.get("choices"):
            raise LLMError(f"error payload: {str(raw.get('error'))[:300]}")
        choice = raw["choices"][0]
        if choice.get("finish_reason") == "length":
            raise LLMError("response truncated (finish_reason=length)")
        msg = choice["message"]
        content = msg.get("content")
        tool_calls = [{"id": tc["id"], "type": "function",
                       "function": {"name": tc["function"]["name"],
                                    "arguments": tc["function"]["arguments"]}}
                      for tc in (msg.get("tool_calls") or [])]
        parsed = schema.model_validate_json(strip_fences(content or "")) if schema is not None else None
        message = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        tin, tout, treason, cost = self._usage(raw)
        return LLMResult(model=spec.id, content=content, tool_calls=tool_calls, parsed=parsed,
                         message=message, input_tokens=tin, output_tokens=tout,
                         reasoning_tokens=treason, cost_usd=cost, provider=raw.get("provider"),
                         latency_s=latency, cached=cached, key=key)

    # ------------------------------------------------------------------ logging
    def _write(self, rec: dict) -> None:
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock:
            if not rec["cached"]:
                self._spent += rec["cost_usd"]
            self._ledger.parent.mkdir(parents=True, exist_ok=True)
            with open(self._ledger, "a") as f:
                f.write(line)
            if self._run_log:
                self._run_log.parent.mkdir(parents=True, exist_ok=True)
                with open(self._run_log, "a") as f:
                    f.write(line)

    def _log(self, r: LLMResult, run_id: str, tags: dict | None, valid: bool) -> None:
        self._write({"ts": time.time(), "run_id": run_id, "model": r.model, "provider": r.provider,
                     "cached": r.cached, "valid": valid, "input_tokens": r.input_tokens,
                     "output_tokens": r.output_tokens, "reasoning_tokens": r.reasoning_tokens,
                     "cost_usd": r.cost_usd, "latency_s": round(r.latency_s, 3),
                     "tool_calls": len(r.tool_calls), "key": r.key, **(tags or {})})

    def _log_raw_failure(self, spec, raw, run_id, tags, key, latency, err) -> None:
        tin, tout, treason, cost = self._usage(raw)
        self._write({"ts": time.time(), "run_id": run_id, "model": spec.id,
                     "provider": raw.get("provider"), "cached": False, "valid": False,
                     "error": str(err)[:300], "input_tokens": tin, "output_tokens": tout,
                     "reasoning_tokens": treason, "cost_usd": cost, "latency_s": round(latency, 3),
                     "tool_calls": 0, "key": key, **(tags or {})})
