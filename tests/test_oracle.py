"""Oracle-context diagnostic: what it puts in the bundle, and that it respects the budget."""

from carr.context.oracle import build_oracle
from carr.schema import GroundTruth, HumanComment, PRInput, PRRecord

SRC = """\
import os


def helper(x):
    return x + 1


def target(a, b):
    total = a + b
    if total > 10:
        return helper(total)
    return total
"""


def _record(comments, diff="--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-x\n+y\n"):
    pr = PRInput(task_id="t__1", repo="o/r", title="t", description="", base_commit="0" * 40,
                 diff=diff, changed_files=("m.py",))
    return PRRecord(input=pr, truth=GroundTruth(difficulty="Type1_Direct", comments=tuple(comments)),
                    repo_clone_url="https://example.invalid/r.git")


def _comment(cid, line, file="m.py"):
    return HumanComment(comment_id=cid, body="b", file=file, line=line, is_in_diff=True)


def test_enclosing_function_of_each_comment(tmp_path):
    (tmp_path / "m.py").write_text(SRC)
    b = build_oracle(_record([_comment("c1", 10)]), tmp_path)
    assert b.condition == "O"
    assert [(s.path, s.start_line, s.end_line) for s in b.snippets] == [("m.py", 8, 12)]
    assert b.build_stats["reachable"] == 1 and b.build_stats["enclosing"] == 1


def test_unreachable_and_missing_comments_are_skipped(tmp_path):
    (tmp_path / "m.py").write_text(SRC)
    b = build_oracle(_record([_comment("gone", None), _comment("nofile", 3, "missing.py")]), tmp_path)
    assert b.snippets == ()
    assert b.build_stats["reachable"] == 1 and b.build_stats["missing_file"] == 1


def test_overlapping_units_merge_and_budget_holds(tmp_path):
    (tmp_path / "m.py").write_text(SRC)
    b = build_oracle(_record([_comment("c1", 9), _comment("c2", 11), _comment("c3", 5)]), tmp_path)
    assert [(s.start_line, s.end_line) for s in b.snippets] == [(4, 5), (8, 12)]
    tiny = build_oracle(_record([_comment("c1", 9)]), tmp_path, budget=5)
    assert tiny.snippets == () and tiny.build_stats["skipped_budget"] == 1
