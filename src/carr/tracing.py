"""Optional LangSmith tracing. OFF unless LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set
(e.g. in .env); then every reviewed PR becomes one trace in the LANGSMITH_PROJECT project.

What shows up, and where it comes from:
  - graph nodes, the C subgraph, the parallel specialists: LangGraph traces these itself
    (its runnables report to LangSmith when the env var is set). No code needed.
  - LLM calls: our LLMClient talks to OpenRouter through the plain OpenAI SDK, which LangSmith
    cannot see, so LLMClient.call is wrapped with @traceable(run_type="llm") (llm/client.py).
  - C's tool calls: executed by our own `tools` node, so each one is wrapped as a "tool" run
    (run_tool below).
@traceable nests under whatever run is active (a LangGraph node), via context variables.
When tracing is off it only calls the function: outputs, cache keys and spend are unchanged.

Replaying a finished run with tracing on is free: every LLM call is a cache hit (marked
cached=true in the trace) and the trace shows the same messages the original run saw.
"""

from typing import Any

from langsmith import traceable


def graph_config(task_id: str, condition: str, **meta: Any) -> dict:
    """LangGraph invoke config: names the trace and makes it filterable in the LangSmith UI."""
    return {"run_name": f"review {task_id}",
            "tags": [f"condition:{condition}", *(f"{k}:{v}" for k, v in meta.items())],
            "metadata": {"task_id": task_id, "condition": condition, **meta}}


def llm_inputs(inputs: dict) -> dict:
    """What the trace shows as the LLM call's input: the chat, plus what shaped the reply."""
    schema = inputs.get("schema")
    return {"messages": inputs["messages"], "model": inputs["model"],
            "tools": [t["function"]["name"] for t in inputs.get("tools") or []] or None,
            "schema": schema.__name__ if schema is not None else None,
            "max_tokens": inputs.get("max_tokens")}


def llm_outputs(r: Any) -> dict:
    """LLMResult -> the chat-completion shape LangSmith renders, with token usage."""
    return {"choices": [{"message": r.message}],
            "usage_metadata": {"input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                               "total_tokens": r.input_tokens + r.output_tokens,
                               "total_cost": 0.0 if r.cached else r.cost_usd},
            "cached": r.cached, "original_cost_usd": r.cost_usd, "provider": r.provider}


@traceable(run_type="tool", process_inputs=lambda d: {"arguments": d["arguments"]},
           process_outputs=lambda out: {"result": out[0], "ok": out[1]})
def run_tool(tools: Any, name: str, arguments: str) -> tuple[str, bool]:
    """One exploration tool call of C's agent, as its own run (named after the tool)."""
    return tools.run(name, arguments)
