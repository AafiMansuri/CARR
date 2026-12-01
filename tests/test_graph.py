"""Graph tests with a scripted fake LLM client: checks wiring and the code-side rules
(fan-in, merge logic, critique filtering, failure handling) without any API calls."""

from types import SimpleNamespace

from carr.llm.client import LLMError
from carr.review.graph import (Consolidation, Critique, Group, IssueList, RunContext, Verdict,
                               build_graph)
from carr.schema import IssueDraft, PRInput

PR = PRInput(task_id="t__1", repo="o/r", title="t", description="", base_commit="abc",
             diff="+x = 1\n", changed_files=("a.py",))


def draft(line):
    return IssueDraft(file="a.py", start_line=line, description=f"d{line}", evidence="x = 1")


class FakeClient:
    """Answers by schema type (and by role for specialists); records every call."""

    def __init__(self, specialist=None, consolidation=None, critique=None, fail=()):
        self.specialist = specialist or {}
        self.consolidation = consolidation
        self.critique = critique
        self.fail = set(fail)
        self.calls = []

    def call(self, model, messages, *, run_id, schema, tags, **kw):
        self.calls.append(tags["node"])
        if tags["node"] in self.fail:
            raise LLMError("boom")
        if schema is IssueList:
            parsed = IssueList(issues=self.specialist.get(tags["node"], []))
        elif schema is Consolidation:
            parsed = self.consolidation
        else:
            parsed = self.critique
        return SimpleNamespace(parsed=parsed)


def run(client, max_issues=8):
    g = build_graph("A")
    return g.invoke({"pr": PR, "repo_path": "/tmp"},
                    context=RunContext(client=client, model="debug", run_id="r0", max_issues=max_issues))


def test_fan_in_merge_and_critique():
    client = FakeClient(
        specialist={"correctness": [draft(1), draft(2)], "integration": [draft(1)],
                    "maintainability": [draft(9)]},
        consolidation=Consolidation(groups=[
            Group(ids=["correctness-1", "integration-1"], keep="correctness-1", severity="critical"),
            Group(ids=["correctness-2"], keep="correctness-2", severity="moderate"),
            Group(ids=["bogus-7", "maintainability-1"], keep="bogus-7", severity="none"),
        ]),
        critique=Critique(verdicts=[Verdict(id="correctness-2", keep=False, reason="unsupported")]),
    )
    s = run(client)
    assert len(s["drafts"]) == 4                                   # reducer concatenated 3 branches
    merged = {i.id: i for i in s["consolidated"]}
    assert set(merged) == {"correctness-1", "correctness-2", "maintainability-1"}
    assert merged["correctness-1"].sources == ("correctness", "integration")
    assert merged["correctness-1"].severity == "critical"
    assert merged["maintainability-1"].severity == "none"         # unknown id ignored, valid kept
    assert {i.id for i in s["final"]} == {"correctness-1", "maintainability-1"}  # only explicit drop
    assert s["bundle"].condition == "A"
    assert client.calls.count("consolidate") == 1 and client.calls.count("critique") == 1


def test_ids_missing_from_groups_are_kept():
    client = FakeClient(specialist={"correctness": [draft(1), draft(2)]},
                        consolidation=Consolidation(groups=[]),
                        critique=Critique(verdicts=[]))
    s = run(client)
    assert {i.id for i in s["consolidated"]} == {"correctness-1", "correctness-2"}
    assert any("not grouped" in e for e in s["errors"])


def test_specialist_failure_does_not_stop_graph_and_cap_enforced():
    client = FakeClient(specialist={"integration": [draft(n) for n in range(1, 12)]},
                        fail={"correctness"},
                        consolidation=Consolidation(groups=[]),
                        critique=Critique(verdicts=[]))
    s = run(client, max_issues=8)
    assert len(s["drafts"]) == 8                                   # 11 returned, capped at 8
    assert any(e.startswith("correctness:") for e in s["errors"])


def test_no_issues_skips_consolidate_and_critique_calls():
    client = FakeClient()
    s = run(client)
    assert s["final"] == [] and "consolidate" not in client.calls and "critique" not in client.calls
