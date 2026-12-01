import pytest
from pydantic import ValidationError

from carr.schema import (ContextBundle, GroundTruth, HumanComment, Issue, IssueDraft,
                         PRInput, PRRecord, Snippet)


def make_input(**kw):
    base = dict(task_id="ragas__2474", repo="vibrantlabsai/ragas", title="t", description="",
                base_commit="63d5f54", diff="+x = 1\n", changed_files=("a.py",))
    return PRInput(**{**base, **kw})


def test_pr_input_has_no_ground_truth_fields():
    # The leakage guard: the graph's input type cannot carry the label or comments.
    assert "difficulty" not in PRInput.model_fields
    assert "comments" not in PRInput.model_fields


def test_models_are_frozen():
    pr = make_input()
    with pytest.raises(ValidationError):
        pr.title = "changed"


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        make_input(difficulty="Type1_Direct")


def test_record_splits_input_and_truth():
    truth = GroundTruth(difficulty="Type2_Contextual", comments=(
        HumanComment(comment_id="c_1", body="b", file="a.py", line=None, is_in_diff=True),))
    rec = PRRecord(input=make_input(), truth=truth, repo_clone_url="https://x/y.git")
    assert rec.truth.comments[0].line is None


def test_render_always_has_diff_and_hides_source_and_reason():
    snip = Snippet(path="b.py", start_line=3, end_line=5, text="def f(): ...",
                   source="caller", reason="SECRET-REASON")
    a = ContextBundle(condition="A", diff="+x = 1\n", token_count=5)
    c = ContextBundle(condition="C", diff="+x = 1\n", snippets=(snip,), token_count=20)
    assert "+x = 1" in a.render() and "+x = 1" in c.render()
    assert "b.py (lines 3-5)" in c.render()
    assert "SECRET-REASON" not in c.render() and "caller" not in c.render()
    assert "condition" not in c.render().lower()


def test_bundle_requires_diff():
    with pytest.raises(ValidationError):
        ContextBundle(condition="B", token_count=0)


def test_issue_draft_schema_is_minimal():
    # This schema is what the LLM sees: category/severity/id must NOT be in it.
    props = set(IssueDraft.model_json_schema()["properties"])
    assert props == {"file", "start_line", "end_line", "description", "evidence"}


def test_draft_normalises_bad_range():
    d = IssueDraft(file="a.py", start_line=10, end_line=9, description="d", evidence="e")
    assert d.end_line is None


def test_issue_from_draft_and_immutable_update():
    d = IssueDraft(file="a.py", start_line=10, description="d", evidence="e")
    issue = Issue.from_draft(d, category="integration", index=3)
    assert issue.id == "integration-3" and issue.sources == ("integration",)
    merged = issue.model_copy(update={"severity": "moderate",
                                      "sources": ("integration", "correctness")})
    assert issue.severity is None and merged.severity == "moderate"


def test_invalid_category_rejected():
    d = IssueDraft(file="a.py", start_line=1, description="d", evidence="e")
    with pytest.raises(ValidationError):
        Issue.from_draft(d, category="security", index=1)
