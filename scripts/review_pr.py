"""Review one PR with a human in the loop (demo of LangGraph interrupt + checkpointing).

  uv run python scripts/review_pr.py agents__3524                 # setup A, dev PR
  uv run python scripts/review_pr.py falcon__2446 --condition C

The pipeline runs as usual up to critique, then pauses at `human_review`: you see each issue
that would be posted and approve it (Enter), reject it (r), edit its text (e), approve all the
rest (a) or reject all the rest (x). Your answers resume the paused run on the same thread.

Same model and run_id as the experiment runs, so on a dev PR that was already reviewed
every LLM call is a cache hit and the demo is free. Not part of the experiment: nothing is
written to results/ except the LLM-call log.
"""

import argparse
import sys
import textwrap
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from carr.data.loader import load_records, load_split
from carr.data.repos import checkout
from carr.llm.client import LLMClient
from carr.review.graph import RunContext, build_graph
from carr.tracing import graph_config


def ask(issues: list[dict]) -> dict:
    decisions, edits, rest = {}, {}, None
    for n, i in enumerate(issues, 1):
        lines = f"{i['start_line']}" if not i.get("end_line") else f"{i['start_line']}-{i['end_line']}"
        print(f"\n[{n}/{len(issues)}] {i['id']}  ({i.get('severity') or 'severity ?'})  {i['file']}:{lines}")
        print(textwrap.indent(textwrap.fill(i["description"], 100), "    "))
        if rest is not None:
            decisions[i["id"]] = rest
            print(f"    -> {rest}")
            continue
        choice = input("    approve [Enter] / reject [r] / edit [e] / approve rest [a] / reject rest [x]: ").strip().lower()
        if choice == "r":
            decisions[i["id"]] = "reject"
        elif choice == "e":
            edits[i["id"]] = input("    new text: ").strip() or i["description"]
        elif choice in ("a", "x"):
            rest = "approve" if choice == "a" else "reject"
            decisions[i["id"]] = rest
        else:
            decisions[i["id"]] = "approve"
    return {"decisions": decisions, "edits": edits}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("--condition", default="A", choices=("A", "B", "C"))
    ap.add_argument("--model", default="deepseek-v3.1")
    ap.add_argument("--run-id", default="r0", help="r0 = the experiment runs' samples (cache hits)")
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if args.task_id in load_split("test") and not args.allow_test:
        sys.exit("That is a TEST PR: pass --allow-test (invariant 2).")

    rec = load_records()[args.task_id]
    client = LLMClient(run_log=Path("results/_logs/review_pr_calls.jsonl"))
    graph = build_graph(args.condition, hitl=True, checkpointer=InMemorySaver())
    config = {**graph_config(args.task_id, args.condition, mode="hitl-demo"),
              "configurable": {"thread_id": f"{args.task_id}-{uuid.uuid4().hex[:8]}"}}
    ctx = RunContext(client=client, model=args.model, run_id=args.run_id)

    print(f"Reviewing {args.task_id} ({args.condition}): {rec.input.title}")
    state = graph.invoke({"pr": rec.input, "repo_path": str(checkout(rec))}, config, context=ctx)
    while "__interrupt__" in state:                       # paused at human_review
        payload = state["__interrupt__"][0].value
        print(f"\nPaused before posting: {len(payload['issues'])} issue(s) for review.")
        # A resume is a new invoke, so LangSmith records it as a second trace on the same
        # thread_id (Threads tab groups them); named so the two are easy to tell apart.
        resume_cfg = {**config, "run_name": f"resume {args.task_id} (human decisions)"}
        state = graph.invoke(Command(resume=ask(payload["issues"])), resume_cfg, context=ctx)

    approved = state.get("approved", state.get("final", []))
    print(f"\nPosted {len(approved)} of {len(state.get('final', []))} issues "
          f"({len(state.get('drafts', []))} drafted, {len(state.get('consolidated', []))} after merging).")
    for i in approved:
        print(f"  - {i.id} {i.file}:{i.start_line}  {i.description[:110]}")
    print(f"LLM spend for this review: see results/_logs/review_pr_calls.jsonl (project total ${client.spent:.2f})")


if __name__ == "__main__":
    main()
