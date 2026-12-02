"""Condition C (v2): the repository tools (deterministic, no LLM), pick resolution, and the
two-phase agent loop driven by a scripted model."""

import json
from types import SimpleNamespace

from carr.context.agentic import agent as A
from carr.context.agentic.tools import (AddContext, FindCallers, FindDefinition, ListDir, Outline,
                                        Pick, ReadFile, RepoTools, SearchCode, SelectReply,
                                        tool_specs)
from test_static_expansion import DIFF, PR, make_repo


def tools(tmp_path, budget=6000):
    return RepoTools(make_repo(tmp_path), DIFF, budget)


# --------------------------------------------------------------------------- tools


def test_specs_are_openai_functions_without_titles():
    specs = tool_specs()
    assert [s["function"]["name"] for s in specs] == [
        "search_code", "find_definition", "find_callers", "outline", "read_file", "list_dir", "finish"]
    assert "title" not in json.dumps(specs)


def test_search_definition_read_list(tmp_path):
    t = tools(tmp_path)
    out = t.search_code(SearchCode(pattern="save("))
    assert "pkg/api.py:5:" in out and "matching lines" in out
    assert t.search_code(SearchCode(pattern="nothing_like_this")).startswith("No matches")
    d = t.find_definition(FindDefinition(name="pkg.util.normalise"))   # module prefix stripped
    assert "pkg/util.py:1-3  def normalise(record):" in d
    r = t.read_file(ReadFile(path="pkg/util.py", start_line=2, end_line=3))
    assert r.splitlines()[0] == "pkg/util.py (lines 2-3 of 7):" and "2 |" in r
    s = t.read_file(ReadFile(path="pkg/store.py"))
    assert "[* = line already shown" in s and "5*|" in s and "1 |" in s
    assert "store.py" in t.list_dir(ListDir(path="pkg"))


def test_outline_marks_changed_definitions(tmp_path):
    t = tools(tmp_path)
    o = t.outline(Outline(path="pkg/store.py"))
    assert "4-8  def save(record, path):  [changed by the PR]" in o
    u = t.outline(Outline(path="pkg/util.py"))
    assert "1-3  def normalise(record):" in u and "changed" not in u
    assert t.outline(Outline(path="nope.py")).startswith("Error")


def test_find_callers_skips_definitions_and_names_enclosing_function(tmp_path):
    t = tools(tmp_path)
    c = t.find_callers(FindCallers(name="save"))
    assert "pkg/api.py:5  in handle (4-6)" in c
    assert "def save" not in c                                  # the definition is not a call
    assert c.index("pkg/api.py") < c.index("tests/test_store.py")   # non-test first
    assert "x.save()" in c                                      # name-based: other `save` too
    assert t.find_callers(FindCallers(name="unrelated_helper")).startswith("No calls")


def test_errors_are_results_and_paths_stay_inside(tmp_path):
    t = tools(tmp_path)
    assert t.read_file(ReadFile(path="../../etc/passwd")).startswith("Error")
    assert "Did you mean: pkg/util.py" in t.read_file(ReadFile(path="util.py"))
    assert t.list_dir(ListDir(path="..")).startswith("Error")
    assert t.search_code(SearchCode(pattern="(", regex=True)).startswith("Error")
    msg, ok = t.run("read_file", "{not json")
    assert not ok and msg.startswith("Error: invalid arguments")
    msg, ok = t.run("add_context", "{}")              # no longer a tool in v2
    assert not ok and "unknown tool" in msg


def test_add_context_rules(tmp_path):
    t = tools(tmp_path)
    sel, used, msg = t.add_context(AddContext(path="pkg/util.py", start_line=1, end_line=3, reason="a"), [])
    assert msg.startswith("Added") and len(sel) == 1 and used > 0
    sel, _, msg = t.add_context(AddContext(path="pkg/util.py", start_line=3, end_line=7, reason="b"), sel)
    assert "merged" in msg and [(s.start, s.end) for s in sel] == [(1, 7)]
    sel2, _, msg = t.add_context(AddContext(path="pkg/store.py", start_line=4, end_line=6, reason="c"), sel)
    assert msg.startswith("Not added: the diff already shows") and sel2 == sel


def test_picks_resolve_symbols_and_respect_budget_order(tmp_path):
    t = tools(tmp_path)
    sel, log = t.apply_picks([
        Pick(path="pkg/api.py", symbol="handle", reason="caller"),
        Pick(path="pkg/util.py", symbol="pkg.util.normalise", reason="callee"),   # tail match
        Pick(path="pkg/util.py", symbol="missing_fn", reason="x"),
        Pick(path="tests/test_store.py", start_line=4, end_line=5, reason="test"),
        Pick(path="pkg/store.py", symbol="save", reason="rest of changed fn"),  # diff: 3 of 5 lines
        Pick(path="pkg/store.py", start_line=4, end_line=6, reason="in diff"),   # all in diff
    ])
    assert [(s.path, s.start, s.end) for s in sorted(sel, key=lambda s: s.path)] == [
        ("pkg/api.py", 4, 6), ("pkg/store.py", 4, 8), ("pkg/util.py", 1, 3),
        ("tests/test_store.py", 4, 5)]
    assert [e["ok"] for e in log] == [True, True, False, True, True, False]
    tight = tools(tmp_path / "x", budget=30)   # handle costs 37, util 6-7 costs 25
    sel, log = tight.apply_picks([Pick(path="pkg/api.py", symbol="handle", reason="big"),
                                  Pick(path="pkg/util.py", start_line=6, end_line=7, reason="small")])
    assert [e["ok"] for e in log] == [False, True]          # skipped, then a smaller one fits


# --------------------------------------------------------------------------- loop


def call(tool, **args):
    return {"id": f"call_{tool}_{len(json.dumps(args))}", "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args)}}


class ScriptedClient:
    """Plays back one list of tool calls per exploration turn ([] = answer in text), then
    returns `picks` for the selection call (recognised by its schema)."""

    def __init__(self, turns, picks=()):
        self.turns, self.picks, self.seen, self.select_msgs = list(turns), list(picks), [], None

    def call(self, model, messages, *, run_id, tools=None, schema=None, **kw):
        if schema is SelectReply:
            self.select_msgs = messages
            return SimpleNamespace(parsed=SelectReply(picks=self.picks), input_tokens=50,
                                   output_tokens=5, cost_usd=0.001)
        self.seen.append(list(messages))
        tcs = self.turns.pop(0) if self.turns else []
        msg = {"role": "assistant", "content": "thinking"}
        if tcs:
            msg["tool_calls"] = tcs
        return SimpleNamespace(content="thinking", tool_calls=tcs, message=msg,
                               input_tokens=100, output_tokens=10, cost_usd=0.001)


def run(tmp_path, turns, picks=()):
    client = ScriptedClient(turns, picks)
    b = A.build_agentic(PR, make_repo(tmp_path), client, "m", "r")
    return b, client


def test_explore_then_select(tmp_path):
    b, client = run(tmp_path, [
        [call("outline", path="pkg/store.py"), call("find_callers", name="save")],
        [call("finish", rationale="found caller")],
    ], picks=[Pick(path="pkg/api.py", symbol="handle", reason="caller")])
    assert b.condition == "C" and [s.path for s in b.snippets] == ["pkg/api.py"]
    assert b.build_stats["stop"] == "finish" and b.build_stats["turns"] == 2
    assert b.retrieval.tool_calls == 3 and b.retrieval.input_tokens == 250   # 2 turns + select
    # every tool_call id was answered before the next model call
    last = client.seen[-1]
    ids = [tc["id"] for m in last if m["role"] == "assistant" for tc in m.get("tool_calls", [])]
    assert ids == [m["tool_call_id"] for m in last if m["role"] == "tool"]
    # the selector saw the exploration results as text
    log = client.select_msgs[1]["content"]
    assert "Call: find_callers" in log and "pkg/api.py:5  in handle (4-6)" in log
    assert "### pkg/api.py (lines 4-6)" in b.render()


def test_no_picks_gives_diff_only_bundle(tmp_path):
    b, _ = run(tmp_path, [[]])
    assert b.build_stats["stop"] == "no_tool_calls" and b.snippets == ()
    assert "Additional context" not in b.render()


def test_turn_cap_still_selects(tmp_path):
    b, client = run(tmp_path, [[call("list_dir", path=".")] for _ in range(20)],
                    picks=[Pick(path="pkg/util.py", symbol="normalise", reason="x")])
    assert b.build_stats["stop"] == "turn_cap" and b.build_stats["turns"] == A.MAX_TURNS
    assert len(client.seen) == A.MAX_TURNS and len(b.snippets) == 1
    assert client.seen[-1][-1]["content"].endswith(A.LAST_TURN)
    assert client.seen[1][-1]["content"] == "Turn 1 of 10 used."


def test_too_many_calls_in_one_turn_get_error_results(tmp_path):
    b, _ = run(tmp_path, [[call("list_dir", path=f"{'./' * k}pkg") for k in range(7)],
                          [call("finish", rationale="x")]])
    errs = [t for t in b.build_stats["trace"] if t.get("tool") == "list_dir" and not t["ok"]]
    assert len(errs) == 2
