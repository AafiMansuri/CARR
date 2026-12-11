"""LangSmith tracing: spans nest the way the UI should show them, and tracing never changes
results. A capturing LangSmith client stands in for the server, so nothing leaves the machine."""

import json

from langsmith import Client, tracing_context

from carr.context.agentic import agent as A
from carr.context.agentic.tools import Pick
from carr.llm.client import LLMClient
from carr.review.graph import RunContext, build_graph
from carr.tracing import graph_config
from test_agentic import PR as C_PR, ScriptedClient, call
from test_graph import PR
from test_llm_client import FakeOpenAI, _raw
from test_static_expansion import make_repo


class Capture(Client):
    """Records create/update calls instead of sending them."""

    def __init__(self):
        super().__init__(api_key="test", api_url="http://127.0.0.1:9", auto_batch_tracing=False)
        self.got = {}

    def create_run(self, name, inputs, run_type, **kw):
        self.got[str(kw["id"])] = {"name": name, "type": run_type, "inputs": inputs,
                                   "parent": str(kw.get("parent_run_id")), "tags": kw.get("tags") or []}

    def update_run(self, run_id, **kw):
        self.got.setdefault(str(run_id), {})["outputs"] = kw.get("outputs")

    def tree(self):
        name = {rid: r["name"] for rid, r in self.got.items()}
        return {(r["type"], r["name"], name.get(r["parent"])) for r in self.got.values()}


def review_A(tmp_path):
    llm = LLMClient(cache_dir=tmp_path / "c", ledger_path=tmp_path / "l.jsonl",
                    openai_client=FakeOpenAI([_raw(json.dumps({"issues": []}))] * 3))
    return build_graph("A").invoke(
        {"pr": PR, "repo_path": "/tmp"}, graph_config("t__1", "A", split="dev"),
        context=RunContext(client=llm, model="deepseek-v3.1", run_id="r0"))


def test_pr_trace_nests_nodes_and_llm_calls(tmp_path):
    cap = Capture()
    with tracing_context(enabled=True, client=cap, project_name="test"):
        review_A(tmp_path)
    t = cap.tree()
    assert ("chain", "review t__1", None) in t                    # one trace per PR
    for node in ("correctness", "integration", "maintainability"):  # parallel specialists
        assert ("chain", node, "review t__1") in t
        assert ("llm", f"llm {node}", node) in t                   # each LLM call under its node
    root = next(r for r in cap.got.values() if r["name"] == "review t__1")
    assert {"condition:A", "split:dev"} <= set(root["tags"])
    llm = next(r for r in cap.got.values() if r["name"] == "llm correctness")
    assert llm["inputs"]["schema"] == "IssueList" and llm["inputs"]["messages"]
    usage = llm["outputs"]["usage_metadata"]
    assert usage["input_tokens"] == 100 and usage["total_cost"] == 0.01


def test_tracing_off_sends_nothing_and_changes_nothing(tmp_path):
    cap = Capture()
    with tracing_context(enabled=True, client=cap, project_name="test"):
        on = review_A(tmp_path / "on")
    off_cap = Capture()
    with tracing_context(enabled=False, client=off_cap):
        off = review_A(tmp_path / "off")
    assert off_cap.got == {}
    assert on["drafts"] == off["drafts"] and on["final"] == off["final"]


def test_agent_tool_calls_are_tool_spans(tmp_path):
    client = ScriptedClient([[call("outline", path="pkg/store.py"), call("find_callers", name="save")],
                             [call("finish", rationale="done")]],
                            picks=[Pick(path="pkg/api.py", symbol="handle", reason="caller")])
    cap = Capture()
    with tracing_context(enabled=True, client=cap, project_name="test"):
        A.build_agentic(C_PR, make_repo(tmp_path), client, "m", "r")
    tools = {r["name"]: r for r in cap.got.values() if r["type"] == "tool"}
    assert set(tools) == {"outline", "find_callers", "finish"}
    assert all(r["parent"] and cap.got[r["parent"]]["name"] == "tools" for r in tools.values())
    assert "save" in tools["find_callers"]["inputs"]["arguments"]
    assert tools["find_callers"]["outputs"]["ok"] is True
