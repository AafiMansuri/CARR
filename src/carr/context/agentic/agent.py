"""Condition C: a ReAct retrieval agent, as a LangGraph subgraph. Two phases (C v2, Dec 2).

    START -> agent --(tool calls)--> tools --(not done)--> agent ...
               |                       |
               +--(no tool calls)------+--(finish / turn cap)--> select -> build -> END

Phase 1, explore (`agent` <-> `tools`): a ReAct loop with read-only tools. Each `agent` step
is one LLM call; the model either asks for tools or answers in text (treated as finishing).
`tools` runs that turn's calls and appends one tool message per call. Errors are tool
results, so the loop continues. The two conditional edges are where "the agent decides";
code enforces the turn cap regardless.

Phase 2, select (`select`): one structured call reads the PR, the diff and the whole
exploration log, and returns picks (a function/class by name, or a line range), most
important first. Code resolves them and applies the rules: real code only, nothing the
diff already shows, overlaps merged, budget enforced.

Why two phases (v1 traces, Dec 1): with selection as a tool inside the loop, the agent
explored until the last turns, then added little (~10% of its budget, first add at turn ~8
of 10), and anything not added at the cap was lost. Separating them means turns go to
exploration, the selection sees everything that was found, and the cap can't lose it.
This mirrors a common production pattern: gather candidates, then choose what to keep.

`build` turns the selection into the same ContextBundle type A and B produce.
"Retrieve, then review" (roadmap Section 4): reviewers, consolidator and critique are
untouched (invariant 1).

Hand-built rather than LangGraph's prebuilt `create_react_agent`: the prebuilt agent needs a
LangChain chat model, which would bypass our client (cache, pinned provider, cost ledger).
With our client every call is cached by its full message history, and the tools are
deterministic, so a whole agent run replays exactly and for free.
"""

import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from carr.context.agentic.tools import RepoTools, SelectReply, Selection, tool_specs
from carr.context.diff_only import build_diff_only
from carr.llm.client import LLMClient, LLMError
from carr.review.prompts import render_pr_header
from carr.schema import ContextBundle, PRInput, RetrievalStats
from carr.tracing import run_tool
from carr.tokens import count_tokens

BUDGET_TOKENS = 6000      # locked Dec 1: same extra-context budget as B (equal-budget B vs C)
MAX_TURNS = 10            # default exploration LLM calls per PR (run config: agent_max_turns)
MAX_CALLS_PER_TURN = 5    # extra parallel calls in one turn get an error result
AGENT_MAX_TOKENS = 2000
SELECT_MAX_TOKENS = 4000
PREVIEW_CHARS = 300       # how much of each tool result the trace keeps

EXPLORE_SYSTEM = """\
You explore a repository to find context for a code review. Three reviewers will review \
this pull request. They see the PR description and the full diff, and nothing else; they \
cannot open files. When you finish exploring, you will choose which of the code you found \
to show them (up to {budget} tokens).

Find the code outside the diff that a reviewer needs to judge whether the change is correct \
and fits the codebase. Typically:
- callers of functions or methods whose signature or behaviour the PR changes;
- definitions of functions, classes or constants the changed code relies on;
- the rest of a changed function or class when the diff shows only part of it;
- tests or configuration related to the change.

How to explore:
- The repository is checked out as it is after the PR; line numbers refer to that version.
- outline shows a file's functions and classes with line ranges, marking the changed ones. \
Use it instead of reading whole files to find your way around.
- find_callers shows where a function is used; find_definition shows where something the \
change uses is defined.
- Reviewers already see the diff (read_file marks those lines with *). Spend your turns \
on code they do not have.
- Make several tool calls in one turn when they do not depend on each other.
- You have at most {turns} turns. Call finish when you have found what the reviewers need, \
or if the diff is self-contained.
- Do not review the code yourself; only gather context."""

LAST_TURN = "This is your last exploration turn. After it you will choose the code to show."

SELECT_SYSTEM = """\
You choose the repository code that three code reviewers will see alongside a pull request. \
They see the PR description and the full diff, and nothing else. Below are the PR and the \
log of an exploration of the repository.

Return picks, most important first: code outside the diff that helps a reviewer judge \
whether the change is correct and fits the codebase (callers of changed code, definitions \
the change relies on, unchanged parts of changed functions, related tests or configuration).
- Pick code that appears in the exploration log. Prefer whole functions, methods or classes \
via `symbol` (e.g. 'Store.save'); use start_line/end_line for part of a very long one.
- Do not pick code the diff already shows (lines marked * in read_file output).
- Budget: {budget} tokens in total. Picks are added in order and any that does not fit is \
skipped, so put the most useful first. Use the budget for everything that would help; do \
not leave out relevant code to save tokens.
- If the reviewers need nothing beyond the diff, return no picks."""


class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]   # exploration conversation, appended to
    selected: list[Selection]                       # set once, by `select`
    turns: int
    tool_calls: int
    stop: str                                       # finish | no_tool_calls | turn_cap | error
    usage: Annotated[list[dict], operator.add]      # per LLM call: tokens, cost
    trace: Annotated[list[dict], operator.add]      # per tool call / pick, for show_trace.py
    bundle: ContextBundle


@dataclass(frozen=True)
class AgentContext:
    client: LLMClient
    model: str
    run_id: str
    tools: RepoTools
    pr: PRInput
    max_turns: int = MAX_TURNS


def _usage(step: str, r) -> dict:
    return {"step": step, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            "cost_usd": r.cost_usd}


# --------------------------------------------------------------------------- phase 1: explore


def agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    turn = state.get("turns", 0) + 1
    try:
        r = ctx.client.call(ctx.model, state["messages"], run_id=ctx.run_id, tools=tool_specs(),
                            max_tokens=AGENT_MAX_TOKENS,
                            tags={"task_id": ctx.pr.task_id, "node": "retrieve", "turn": turn})
    except LLMError as e:
        # Exploration ends; selection still runs on what was found so far.
        return {"turns": turn, "stop": "error", "trace": [{"turn": turn, "error": str(e)[:300]}]}
    out = {"messages": [r.message], "turns": turn, "usage": [_usage(f"turn {turn}", r)]}
    if r.content and r.content.strip():
        out["trace"] = [{"turn": turn, "thought": r.content.strip()[:PREVIEW_CHARS]}]
    if not r.tool_calls:
        out["stop"] = "no_tool_calls"
    return out


def tools(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    turn = state["turns"]
    calls = state["messages"][-1]["tool_calls"]
    msgs, trace, stop = [], [], None
    for k, tc in enumerate(calls):
        name, args = tc["function"]["name"], tc["function"]["arguments"]
        if k >= MAX_CALLS_PER_TURN:
            result, ok = f"Error: at most {MAX_CALLS_PER_TURN} tool calls per turn; not run.", False
        else:
            result, ok = run_tool(ctx.tools, name, args, langsmith_extra={"name": name})
        # every tool_call id must get exactly one tool message, or the next request is invalid
        msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
        trace.append({"turn": turn, "tool": name, "args": args, "ok": ok,
                      "result_chars": len(result), "result": result[:PREVIEW_CHARS]})
        if name == "finish" and ok:
            stop = "finish"
    cap = ctx.max_turns
    if stop is None and turn >= cap:
        stop = "turn_cap"
    elif stop is None:
        # Status after every turn, so the agent can pace itself instead of discovering the cap.
        status = f"Turn {turn} of {cap} used."
        msgs.append({"role": "user", "content": status + (" " + LAST_TURN if turn == cap - 1 else "")})
    out = {"messages": msgs, "trace": trace, "tool_calls": state.get("tool_calls", 0) + len(calls)}
    if stop:
        out["stop"] = stop
    return out


# --------------------------------------------------------------------------- phase 2: select


def exploration_log(messages: list[dict]) -> str:
    """The exploration conversation as plain text (the system prompt and PR are left out;
    the select prompt has its own copy). Plain text rather than replaying the tool-call
    messages: a structured-output call with tool-call history but no tools is not accepted
    by every provider, and the text form is what a human would read in the trace."""
    out = []
    for m in messages[2:]:
        if m["role"] == "assistant":
            if (m.get("content") or "").strip():
                out.append(f"Explorer: {m['content'].strip()}")
            for tc in m.get("tool_calls", []):
                out.append(f"Call: {tc['function']['name']}({tc['function']['arguments']})")
        elif m["role"] == "tool":
            out.append(f"Result:\n{m['content']}")
    return "\n\n".join(out) or "(no exploration)"


def select_messages(pr: PRInput, budget: int, messages: list[dict]) -> list[dict]:
    user = (f"{render_pr_header(pr)}\n\n{build_diff_only(pr).render()}\n\n"
            f"# Exploration log\n\n{exploration_log(messages)}\n\n"
            "Choose the code the reviewers should see.")
    return [{"role": "system", "content": SELECT_SYSTEM.format(budget=budget)},
            {"role": "user", "content": user}]


def select(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    try:
        r = ctx.client.call(ctx.model, select_messages(ctx.pr, ctx.tools.budget, state["messages"]),
                            run_id=ctx.run_id, schema=SelectReply, max_tokens=SELECT_MAX_TOKENS,
                            tags={"task_id": ctx.pr.task_id, "node": "select"})
    except LLMError as e:
        return {"selected": [], "trace": [{"turn": "select", "error": str(e)[:300]}]}
    selected, log = ctx.tools.apply_picks(r.parsed.picks)
    trace = [{"turn": "select", "pick": e["pick"], "ok": e["ok"], "result": e["result"]} for e in log]
    return {"selected": selected, "trace": trace, "usage": [_usage("select", r)]}


def build(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    selected = state.get("selected", [])
    usage = state.get("usage", [])
    stats = RetrievalStats(tool_calls=state.get("tool_calls", 0),
                           input_tokens=sum(u["input_tokens"] for u in usage),
                           output_tokens=sum(u["output_tokens"] for u in usage),
                           cost_usd=sum(u["cost_usd"] for u in usage))
    draft = ContextBundle(condition="C", diff=ctx.pr.diff, snippets=ctx.tools.snippets(selected),
                          token_count=0, retrieval=stats,
                          build_stats={"version": "v2", "budget": ctx.tools.budget,
                                       "used": ctx.tools.used(selected),
                                       "turns": state.get("turns", 0), "stop": state.get("stop"),
                                       "trace": state.get("trace", [])})
    return {"bundle": draft.model_copy(update={"token_count": count_tokens(draft.render())})}


# --------------------------------------------------------------------------- routing


def after_agent(state: AgentState) -> Literal["tools", "select"]:
    return "select" if state.get("stop") else "tools"


def after_tools(state: AgentState) -> Literal["agent", "select"]:
    return "select" if state.get("stop") else "agent"


def build_agent_graph():
    g = StateGraph(AgentState, context_schema=AgentContext)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("select", select)
    g.add_node("build", build)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent)
    g.add_conditional_edges("tools", after_tools)
    g.add_edge("select", "build")
    g.add_edge("build", END)
    return g.compile()


AGENT_GRAPH = build_agent_graph()


def initial_messages(pr: PRInput, budget: int, max_turns: int = MAX_TURNS) -> list[dict]:
    """The agent sees exactly what A's reviewers see (PR header + full diff), nothing else."""
    user = (f"{render_pr_header(pr)}\n\n{build_diff_only(pr).render()}\n\n"
            "Explore the repository for the context the reviewers need, then call finish.")
    return [{"role": "system", "content": EXPLORE_SYSTEM.format(budget=budget, turns=max_turns)},
            {"role": "user", "content": user}]


def build_agentic(pr: PRInput, worktree: Path, client: LLMClient, model: str, run_id: str,
                  budget: int = BUDGET_TOKENS, max_turns: int = MAX_TURNS) -> ContextBundle:
    ctx = AgentContext(client=client, model=model, run_id=run_id, pr=pr,
                       tools=RepoTools(worktree, pr.diff, budget), max_turns=max_turns)
    # recursion_limit: 2 nodes per turn + select + build; the turn cap is what stops the loop
    state = AGENT_GRAPH.invoke({"messages": initial_messages(pr, budget, max_turns)},
                               context=ctx, config={"recursion_limit": 2 * max_turns + 6,
                                                    "run_name": "retrieval agent"})
    return state["bundle"]
