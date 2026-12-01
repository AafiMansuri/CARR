"""Condition C: the repository tools (deterministic, no LLM) and the agent loop (scripted model)."""

import json
from types import SimpleNamespace

from carr.context.agentic import agent as A
from carr.context.agentic.tools import (AddContext, FindDefinition, ListDir, ReadFile, RepoTools,
                                        SearchCode, tool_specs)
from test_static_expansion import DIFF, PR, make_repo


def tools(tmp_path, budget=6000):
    return RepoTools(make_repo(tmp_path), DIFF, budget)


# --------------------------------------------------------------------------- tools


def test_specs_are_openai_functions_without_titles():
    specs = tool_specs()
    assert [s["function"]["name"] for s in specs] == [
        "search_code", "find_definition", "read_file", "list_dir", "add_context", "finish"]
    assert "title" not in json.dumps(specs)
    assert specs[0]["function"]["description"].startswith("Search the repository")


def test_search_definition_read_list(tmp_path):
    t = tools(tmp_path)
    out = t.search_code(SearchCode(pattern="save("))
    assert "pkg/api.py:5:" in out and "matching lines" in out
    assert t.search_code(SearchCode(pattern="nothing_like_this")).startswith("No matches")
    assert t.search_code(SearchCode(pattern="save(", path="tests")).count("\n") == 2
    d = t.find_definition(FindDefinition(name="pkg.util.normalise"))   # module prefix stripped
    assert "pkg/util.py:1-3  def normalise(record):" in d
    r = t.read_file(ReadFile(path="pkg/util.py", start_line=2, end_line=3))
    assert r.splitlines()[0] == "pkg/util.py (lines 2-3 of 7):" and "2 |" in r
    s = t.read_file(ReadFile(path="pkg/store.py"))
    assert "[* = line already shown" in s and "5*|" in s and "1 |" in s
    assert "more lines; call read_file with start_line=4" in r
    assert "store.py" in t.list_dir(ListDir(path="pkg"))


def test_errors_are_results_and_paths_stay_inside(tmp_path):
    t = tools(tmp_path)
    assert t.read_file(ReadFile(path="../../etc/passwd")).startswith("Error")
    assert "Did you mean: pkg/util.py" in t.read_file(ReadFile(path="util.py"))
    assert t.read_file(ReadFile(path="pkg/util.py", start_line=99)).startswith("Error")
    assert t.list_dir(ListDir(path="..")).startswith("Error")
    assert t.search_code(SearchCode(pattern="(", regex=True)).startswith("Error")
    _, msg, ok = t.run("read_file", "{not json", [])
    assert not ok and msg.startswith("Error: invalid arguments")
    _, msg, ok = t.run("delete_repo", "{}", [])
    assert not ok and "unknown tool" in msg


def test_add_context_budget_merge_and_diff_rule(tmp_path):
    t = tools(tmp_path)
    sel, used, msg = t.add_context(AddContext(path="pkg/util.py", start_line=1, end_line=3, reason="a"), [])
    assert msg.startswith("Added") and len(sel) == 1 and used > 0
    sel, _, msg = t.add_context(AddContext(path="pkg/util.py", start_line=3, end_line=7, reason="b"), sel)
    assert "merged" in msg and [(s.start, s.end) for s in sel] == [(1, 7)]
    assert sel[0].reason == "a; b"
    # the diff shows store.py lines 4-6 (new side): refused, selection unchanged
    sel2, _, msg = t.add_context(AddContext(path="pkg/store.py", start_line=4, end_line=6, reason="c"), sel)
    assert msg.startswith("Not added: the diff already shows") and sel2 == sel
    _, _, msg = t.add_context(AddContext(path="pkg/util.py", start_line=5, end_line=2, reason="d"), [])
    assert msg.startswith("Error: invalid range")
    tiny = tools(tmp_path / "x", budget=10)
    sel3, used3, msg = tiny.add_context(AddContext(path="pkg/api.py", start_line=1, end_line=6, reason="e"), [])
    assert msg.startswith("Not added") and sel3 == [] and used3 == 0


# --------------------------------------------------------------------------- loop


def call(tool, **args):
    return {"id": f"call_{tool}_{len(json.dumps(args))}", "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args)}}


class ScriptedClient:
    """Plays back one list of tool calls per turn; [] means 'answer in text'."""

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def call(self, model, messages, *, run_id, tools, **kw):
        self.seen.append(list(messages))
        tcs = self.turns.pop(0) if self.turns else []
        msg = {"role": "assistant", "content": "thinking"}
        if tcs:
            msg["tool_calls"] = tcs
        return SimpleNamespace(content="thinking", tool_calls=tcs, message=msg,
                               input_tokens=100, output_tokens=10, cost_usd=0.001)


def run(tmp_path, turns):
    client = ScriptedClient(turns)
    b = A.build_agentic(PR, make_repo(tmp_path), client, "m", "r")
    return b, client


def test_loop_reads_adds_and_finishes(tmp_path):
    b, client = run(tmp_path, [
        [call("find_definition", name="normalise")],
        [call("add_context", path="pkg/util.py", start_line=1, end_line=3, reason="callee"),
         call("add_context", path="pkg/api.py", start_line=4, end_line=6, reason="caller")],
        [call("finish", rationale="done")],
    ])
    assert b.condition == "C" and [s.path for s in b.snippets] == ["pkg/api.py", "pkg/util.py"]
    assert b.build_stats["stop"] == "finish" and b.build_stats["turns"] == 3
    assert b.retrieval.tool_calls == 4 and b.retrieval.input_tokens == 300
    # every tool_call id was answered before the next model call
    last = client.seen[-1]
    ids = [tc["id"] for m in last if m["role"] == "assistant" for tc in m.get("tool_calls", [])]
    assert ids == [m["tool_call_id"] for m in last if m["role"] == "tool"]
    assert "### pkg/util.py (lines 1-3)" in b.render()


def test_text_answer_ends_loop_and_empty_bundle_equals_diff_only(tmp_path):
    b, _ = run(tmp_path, [[]])
    assert b.build_stats["stop"] == "no_tool_calls" and b.snippets == ()
    assert "Additional context" not in b.render()


def test_turn_cap_keeps_selection_and_warns_before_last_turn(tmp_path):
    turns = [[call("add_context", path="pkg/util.py", start_line=1, end_line=3, reason="x")]]
    turns += [[call("list_dir", path=".")] for _ in range(20)]
    b, client = run(tmp_path, turns)
    assert b.build_stats["stop"] == "turn_cap" and b.build_stats["turns"] == A.MAX_TURNS
    assert len(client.seen) == A.MAX_TURNS and len(b.snippets) == 1
    assert client.seen[-1][-1]["content"].endswith(A.LAST_TURN)
    assert client.seen[1][-1]["content"].startswith("Turn 1 of 10 used")


def test_too_many_calls_in_one_turn_get_error_results(tmp_path):
    b, _ = run(tmp_path, [[call("list_dir", path=f"{'./' * k}pkg") for k in range(7)],
                          [call("finish", rationale="x")]])
    errs = [t for t in b.build_stats["trace"] if t.get("tool") == "list_dir" and not t["ok"]]
    assert len(errs) == 2
