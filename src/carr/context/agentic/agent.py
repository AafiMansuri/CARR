"""Condition C: a ReAct retrieval agent, as a LangGraph subgraph.

    START -> agent --(tool calls)--> tools --(not done)--> agent ...
               |                       |
               +--(no tool calls)------+--(finish / turn cap)--> build -> END

- `agent`  one LLM call with the tool specs. The model either asks for tools or answers in
           text (treated as finishing).
- `tools`  runs every tool call of that turn (in order), appends one tool message per call,
           and updates the selection in state. Errors are tool results, so the loop continues.
- routing  two conditional edges. This is where "the agent decides": the only branch is
           whether the model asked for tools, plus the hard caps code enforces regardless.
- `build`  turns the selection into the same ContextBundle type A and B produce.

"Retrieve, then review" (roadmap Section 4): the agent only gathers context. The
reviewers, consolidator and critique are untouched (invariant 1).

Hand-built rather than LangGraph's prebuilt `create_react_agent`: the prebuilt agent needs a
LangChain chat model, which would bypass our client (cache, pinned provider, cost ledger).
With our client every turn is cached by its full message history, and the tools are
deterministic, so a whole agent run replays exactly and for free.
"""

import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from carr.context.agentic.tools import RepoTools, Selection, tool_specs
from carr.context.diff_only import build_diff_only
from carr.llm.client import LLMClient, LLMError
from carr.review.prompts import render_pr_header
from carr.schema import ContextBundle, PRInput, RetrievalStats
from carr.tokens import count_tokens

BUDGET_TOKENS = 6000      # locked Dec 1: same extra-context budget as B (equal-budget B vs C)
MAX_TURNS = 10            # default agent LLM calls per PR (run config: agent_max_turns)
MAX_CALLS_PER_TURN = 5    # extra parallel calls in one turn get an error result
AGENT_MAX_TOKENS = 2000
PREVIEW_CHARS = 300       # how much of each tool result the trace keeps

AGENT_SYSTEM = """\
You gather repository context for a code review. When you finish, three reviewers will \
review this pull request. They see the PR description, the full diff, and only the code \
you add with add_context; they cannot open files themselves.

Find the code outside the diff that a reviewer needs to judge whether the change is correct \
and fits the codebase. Typically:
- callers of functions or methods whose signature or behaviour the PR changes;
- definitions of functions, classes or constants the changed code relies on;
- the rest of a changed function or class when the diff shows only part of it;
- tests or configuration related to the change.

Rules:
- The repository is checked out as it is after the PR; line numbers refer to that version.
- add_context copies code from the repository exactly; you choose the file and line range. \
Prefer focused ranges (a function, not a whole file).
- Reviewers already see the diff. Your value is code they would not otherwise see: other \
files, and unchanged parts of the changed files. Do not add code the diff already shows \
(read_file marks those lines with *).
- Budget: at most {budget} tokens of added code in total; add_context reports what is left.
- You have at most {turns} turns. Make several tool calls in one turn whenever they do not \
depend on each other (e.g. find_definition for three names at once).
- Add useful code with add_context as soon as you have found it, not at the end: anything \
not added when the turns run out is lost.
- Call finish as soon as the reviewers have what they need. If the diff is self-contained, \
finish without adding anything.
- Do not review the code yourself; only gather context."""

LAST_TURN = ("You have one turn left. Add any remaining context with add_context and call "
             "finish in this turn.")


class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]   # appended by both nodes
    selected: list[Selection]                       # replaced wholesale by `tools`
    turns: int
    tool_calls: int
    stop: str                                       # finish | no_tool_calls | turn_cap | error
    usage: Annotated[list[dict], operator.add]      # per agent turn: tokens, cost
    trace: Annotated[list[dict], operator.add]      # per tool call, for show_trace.py
    bundle: ContextBundle


@dataclass(frozen=True)
class AgentContext:
    client: LLMClient
    model: str
    run_id: str
    tools: RepoTools
    pr: PRInput
    max_turns: int = MAX_TURNS


# --------------------------------------------------------------------------- nodes


def agent(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    turn = state.get("turns", 0) + 1
    try:
        r = ctx.client.call(ctx.model, state["messages"], run_id=ctx.run_id, tools=tool_specs(),
                            max_tokens=AGENT_MAX_TOKENS,
                            tags={"task_id": ctx.pr.task_id, "node": "retrieve", "turn": turn})
    except LLMError as e:
        # Keep whatever was selected so far; a failed turn ends retrieval, not the review.
        return {"turns": turn, "stop": "error", "trace": [{"turn": turn, "error": str(e)[:300]}]}
    out = {"messages": [r.message], "turns": turn,
           "usage": [{"turn": turn, "input_tokens": r.input_tokens,
                      "output_tokens": r.output_tokens, "cost_usd": r.cost_usd}]}
    if r.content and r.content.strip():
        out["trace"] = [{"turn": turn, "thought": r.content.strip()[:PREVIEW_CHARS]}]
    if not r.tool_calls:
        out["stop"] = "no_tool_calls"
    return out


def tools(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    ctx = runtime.context
    turn = state["turns"]
    selected = list(state.get("selected", []))
    calls = state["messages"][-1]["tool_calls"]
    msgs, trace, stop = [], [], None
    for k, tc in enumerate(calls):
        name, args = tc["function"]["name"], tc["function"]["arguments"]
        if k >= MAX_CALLS_PER_TURN:
            result, ok = f"Error: at most {MAX_CALLS_PER_TURN} tool calls per turn; not run.", False
        else:
            selected, result, ok = ctx.tools.run(name, args, selected)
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
        left = ctx.tools.budget - ctx.tools.used(selected)
        status = (f"Turn {turn} of {cap} used. Context added so far: {len(selected)} "
                  f"range(s); budget left: {left} tokens.")
        if not selected and turn >= cap // 2:
            status += (" Nothing has been added yet: add the code you have found that reviewers "
                       "need now, or call finish if they need nothing beyond the diff.")
        msgs.append({"role": "user", "content": status + (" " + LAST_TURN if turn == cap - 1 else "")})
    out = {"messages": msgs, "selected": selected, "trace": trace,
           "tool_calls": state.get("tool_calls", 0) + len(calls)}
    if stop:
        out["stop"] = stop
    return out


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
                          build_stats={"budget": ctx.tools.budget, "used": ctx.tools.used(selected),
                                       "turns": state.get("turns", 0), "stop": state.get("stop"),
                                       "trace": state.get("trace", [])})
    return {"bundle": draft.model_copy(update={"token_count": count_tokens(draft.render())})}


# --------------------------------------------------------------------------- routing


def after_agent(state: AgentState) -> Literal["tools", "build"]:
    return "build" if state.get("stop") else "tools"


def after_tools(state: AgentState) -> Literal["agent", "build"]:
    return "build" if state.get("stop") else "agent"


def build_agent_graph():
    g = StateGraph(AgentState, context_schema=AgentContext)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("build", build)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent)
    g.add_conditional_edges("tools", after_tools)
    g.add_edge("build", END)
    return g.compile()


AGENT_GRAPH = build_agent_graph()


def initial_messages(pr: PRInput, budget: int, max_turns: int = MAX_TURNS) -> list[dict]:
    """The agent sees exactly what A's reviewers see (PR header + full diff), nothing else."""
    user = (f"{render_pr_header(pr)}\n\n{build_diff_only(pr).render()}\n\n"
            "Gather the context the reviewers need, then call finish.")
    return [{"role": "system", "content": AGENT_SYSTEM.format(budget=budget, turns=max_turns)},
            {"role": "user", "content": user}]


def build_agentic(pr: PRInput, worktree: Path, client: LLMClient, model: str, run_id: str,
                  budget: int = BUDGET_TOKENS, max_turns: int = MAX_TURNS) -> ContextBundle:
    ctx = AgentContext(client=client, model=model, run_id=run_id, pr=pr,
                       tools=RepoTools(worktree, pr.diff, budget), max_turns=max_turns)
    # recursion_limit: 2 nodes per turn + build; the turn cap is what really stops the loop
    state = AGENT_GRAPH.invoke({"messages": initial_messages(pr, budget, max_turns), "selected": []},
                               context=ctx, config={"recursion_limit": 2 * max_turns + 5})
    return state["bundle"]
