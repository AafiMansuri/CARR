"""The review pipeline as a LangGraph workflow.

    START -> context -> {correctness, integration, maintainability} -> consolidate -> critique -> END

- `context` is the only node that differs by condition (chosen in build_graph).
- The three specialists run in parallel (fan-out); `drafts` uses a reducer so their
  outputs are concatenated instead of overwriting each other (fan-in at `consolidate`).
- Each stage writes its own key, so every intermediate result stays inspectable.
- Per-run settings (model, run_id, client) live in the runtime context, not in state.

Optional human-in-the-loop (hitl=True; never used by the experiment runs):

    ... -> critique -> human_review -> END

`human_review` calls LangGraph's `interrupt()` with the issues that would be posted. The run
pauses, its state is saved by the checkpointer, and `invoke(Command(resume=decisions), config)`
on the same thread continues it. On resume LangGraph re-runs the node from the top, so the
node does nothing before `interrupt()` that must not happen twice.
"""

import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import BaseModel

from carr.context.agentic.agent import build_agentic
from carr.context.diff_only import build_diff_only
from carr.context.static_expansion import build_static
from carr.llm.client import LLMClient, LLMError
from carr.review import prompts
from carr.schema import Category, Condition, ContextBundle, Issue, IssueDraft, PRInput, Severity

ROLES: tuple[Category, ...] = ("correctness", "integration", "maintainability")


# --------------------------------------------------------------------------- state & context

class ReviewState(TypedDict, total=False):
    pr: PRInput
    repo_path: str
    bundle: ContextBundle
    drafts: Annotated[list[Issue], operator.add]      # 3 parallel writers -> concatenate
    consolidated: list[Issue]
    final: list[Issue]
    verdicts: list[dict]                              # critique decisions, for analysis
    errors: Annotated[list[str], operator.add]
    approved: list[Issue]                             # hitl only: what the human let through
    human_decisions: list[dict]                       # hitl only: one record per issue


@dataclass(frozen=True)
class RunContext:
    client: LLMClient
    model: str
    run_id: str
    max_issues: int = 8
    agent_max_turns: int = 10   # condition C only
    # Diagnostic O only: task_id -> bundle built from the ground truth by the runner, so the
    # graph itself never reads human comments.
    oracle_bundles: dict | None = None


# --------------------------------------------------------------------------- LLM output schemas

class IssueList(BaseModel):
    issues: list[IssueDraft]


class Group(BaseModel):
    ids: list[str]
    keep: str
    severity: Severity


class Consolidation(BaseModel):
    groups: list[Group]


class Verdict(BaseModel):
    id: str
    keep: bool
    reason: str


class Critique(BaseModel):
    verdicts: list[Verdict]


def _tags(state: ReviewState, node: str) -> dict:
    return {"task_id": state["pr"].task_id, "node": node}


# --------------------------------------------------------------------------- nodes

def context_a(state: ReviewState) -> dict:
    return {"bundle": build_diff_only(state["pr"])}


def context_b(state: ReviewState) -> dict:
    """Static expansion: a fixed rule reads the worktree; no LLM, no agent."""
    return {"bundle": build_static(state["pr"], Path(state["repo_path"]))}


def context_c(state: ReviewState, runtime: Runtime[RunContext]) -> dict:
    """Agentic retrieval: a ReAct subgraph (context/agentic/agent.py) with repo tools.

    The subgraph has its own state (messages, selection, turn count), so it is invoked
    inside this node instead of being added as a node of this graph: only its result, the
    bundle, enters ReviewState. Same model and run_id as the reviewers (roadmap Section 4)."""
    ctx = runtime.context
    return {"bundle": build_agentic(state["pr"], Path(state["repo_path"]), ctx.client,
                                    ctx.model, ctx.run_id,
                                    max_turns=ctx.agent_max_turns)}


def make_specialist(role: Category) -> Callable:
    def specialist(state: ReviewState, runtime: Runtime[RunContext]) -> dict:
        ctx = runtime.context
        msgs = prompts.specialist_messages(state["pr"], state["bundle"], role, ctx.max_issues)
        try:
            r = ctx.client.call(ctx.model, msgs, run_id=ctx.run_id, schema=IssueList,
                                max_tokens=4000, tags=_tags(state, role))
        except LLMError as e:
            return {"drafts": [], "errors": [f"{role}: {e}"]}
        drafts = r.parsed.issues[: ctx.max_issues]  # enforce the cap even if the model ignores it
        return {"drafts": [Issue.from_draft(d, role, i) for i, d in enumerate(drafts, start=1)]}
    specialist.__name__ = role
    return specialist


def consolidate(state: ReviewState, runtime: Runtime[RunContext]) -> dict:
    # Sort: parallel branches finish in any order; a stable prompt keeps cache keys stable.
    issues = sorted(state.get("drafts", []), key=lambda i: (ROLES.index(i.category), i.id))
    if not issues:
        return {"consolidated": []}
    ctx = runtime.context
    by_id = {i.id: i for i in issues}
    try:
        r = ctx.client.call(ctx.model, prompts.consolidator_messages(issues), run_id=ctx.run_id,
                            schema=Consolidation, max_tokens=3000, tags=_tags(state, "consolidate"))
        groups = r.parsed.groups
        errors = []
    except LLMError as e:
        groups, errors = [], [f"consolidate: {e}"]

    # The LLM only decides grouping + severity; code builds the merged issues, so no issue
    # text is ever rewritten. Unknown ids are ignored; each id is used at most once;
    # ids the LLM left out become their own group (severity unknown -> None).
    seen: set[str] = set()
    merged: list[Issue] = []
    for g in groups:
        ids = [i for i in g.ids if i in by_id and i not in seen]
        if not ids:
            continue
        keep = g.keep if g.keep in ids else ids[0]
        seen.update(ids)
        sources = tuple(sorted({by_id[i].category for i in ids}, key=ROLES.index))
        merged.append(by_id[keep].model_copy(update={"severity": g.severity, "sources": sources}))
    missing = [i for i in by_id if i not in seen]
    merged += [by_id[i] for i in missing]
    if missing and not errors:
        errors.append(f"consolidate: {len(missing)} ids not grouped by the model")
    return {"consolidated": merged, "errors": errors}


def critique(state: ReviewState, runtime: Runtime[RunContext]) -> dict:
    issues = state.get("consolidated", [])
    if not issues:
        return {"final": [], "verdicts": []}
    ctx = runtime.context
    try:
        r = ctx.client.call(ctx.model, prompts.critique_messages(state["pr"], state["bundle"], issues),
                            run_id=ctx.run_id, schema=Critique, max_tokens=3000,
                            tags=_tags(state, "critique"))
    except LLMError as e:
        # Fail open: if critique can't run, keep everything (and record it).
        return {"final": issues, "verdicts": [], "errors": [f"critique: {e}"]}
    verdicts = {v.id: v for v in r.parsed.verdicts}
    # An issue without a verdict is kept: critique may only remove what it explicitly rejects.
    final = [i for i in issues if verdicts.get(i.id, Verdict(id=i.id, keep=True, reason="")).keep]
    return {"final": final, "verdicts": [v.model_dump() for v in r.parsed.verdicts]}


def human_review(state: ReviewState) -> dict:
    """Pause for a human before posting. The resume value is
        {"decisions": {issue_id: "approve" | "reject"}, "edits": {issue_id: new description}}
    An issue with no decision is approved (the human only has to act on what they object to);
    an edit replaces the description and approves the issue. Unknown ids are ignored."""
    issues = state.get("final", [])
    if not issues:
        return {"approved": [], "human_decisions": []}
    answer = interrupt({"task_id": state["pr"].task_id,
                        "issues": [i.model_dump(include={"id", "category", "severity", "file",
                                                         "start_line", "end_line", "description",
                                                         "evidence"}) for i in issues]})
    decisions = (answer or {}).get("decisions", {})
    edits = (answer or {}).get("edits", {})
    approved, log = [], []
    for i in issues:
        if i.id in edits:
            approved.append(i.model_copy(update={"description": edits[i.id]}))
            log.append({"id": i.id, "decision": "edit"})
        elif decisions.get(i.id, "approve") == "reject":
            log.append({"id": i.id, "decision": "reject"})
        else:
            approved.append(i)
            log.append({"id": i.id, "decision": "approve"})
    return {"approved": approved, "human_decisions": log}


# --------------------------------------------------------------------------- graph

def context_o(state: ReviewState, runtime: Runtime[RunContext]) -> dict:
    """Oracle diagnostic: a bundle the runner prebuilt from the answer key (context/oracle.py)."""
    return {"bundle": runtime.context.oracle_bundles[state["pr"].task_id]}


CONTEXT_NODES: dict[Condition, Callable] = {"A": context_a, "B": context_b, "C": context_c,
                                            "O": context_o}


def build_graph(condition: Condition, hitl: bool = False, checkpointer=None):
    """hitl=True adds the human_review node and needs a checkpointer (interrupts persist the
    paused state). The experiment always uses hitl=False, so its graph is unchanged."""
    if hitl and checkpointer is None:
        raise ValueError("hitl=True needs a checkpointer, e.g. InMemorySaver()")
    if condition not in CONTEXT_NODES:
        raise NotImplementedError(f"Condition {condition} not implemented yet")
    g = StateGraph(ReviewState, context_schema=RunContext)
    g.add_node("context", CONTEXT_NODES[condition])
    for role in ROLES:
        g.add_node(role, make_specialist(role))
    g.add_node("consolidate", consolidate)
    g.add_node("critique", critique)

    g.add_edge(START, "context")
    for role in ROLES:
        g.add_edge("context", role)            # fan-out
    g.add_edge(list(ROLES), "consolidate")     # fan-in: waits for all three
    g.add_edge("consolidate", "critique")
    if hitl:
        g.add_node("human_review", human_review)
        g.add_edge("critique", "human_review")
        g.add_edge("human_review", END)
        return g.compile(checkpointer=checkpointer)
    g.add_edge("critique", END)
    return g.compile()
