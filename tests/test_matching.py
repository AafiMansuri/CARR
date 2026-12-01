"""Matching and metrics: the one-to-one rule, DUPLICATE, subsets, and metric arithmetic."""

from carr.eval.matching import match_pr
from carr.eval.metrics import pr_counts, summarise
from carr.schema import HumanComment, Issue


def issue(id_, file="a.py", line=10, desc="d"):
    return Issue(id=id_, category="correctness", file=file, start_line=line, description=desc,
                 evidence="e", sources=("correctness",))


def human(cid, file="a.py", line=10, in_diff=True):
    return HumanComment(comment_id=cid, body="b", file=file, line=line, is_in_diff=in_diff)


def J(label, *matches):
    return {"label": label, "matches": list(matches)}


def test_assignment_maximises_number_of_caught_comments():
    # Greedy "best first" could give i1->h1 and leave h2 uncaught; the optimum catches both.
    issues = [issue("i1"), issue("i2")]
    m = match_pr(issues, [human("h1"), human("h2")],
                 {"i1": J("CONFIRMED", "h1", "h2"), "i2": J("CONFIRMED", "h1")})
    assert set(m.pairs) == {("i1", "h2"), ("i2", "h1")}
    assert m.human_status == {"h1": "CAUGHT", "h2": "CAUGHT"}


def test_duplicates_and_tie_break_prefers_same_file_and_close_line():
    issues = [issue("far", line=300), issue("near", line=12), issue("other", file="b.py")]
    js = {i.id: J("CONFIRMED", "h1") for i in issues}
    m = match_pr(issues, [human("h1", line=10)], js)
    assert m.pairs == (("near", "h1"),)
    assert m.issue_status == {"far": "DUPLICATE", "near": "CONFIRMED", "other": "DUPLICATE"}


def test_final_subset_lets_duplicate_take_over():
    issues = [issue("near", line=10), issue("far", line=200)]
    js = {i.id: J("CONFIRMED", "h1") for i in issues}
    m = match_pr(issues, [human("h1")], js, subset={"far"})   # critique dropped "near"
    assert m.issue_status == {"far": "CONFIRMED"}


def test_non_confirmed_labels_pass_through():
    m = match_pr([issue("i1"), issue("i2")], [human("h1")],
                 {"i1": J("FABRICATED"), "i2": J("UNJUDGED")})
    assert m.issue_status == {"i1": "FABRICATED", "i2": "UNJUDGED"} and m.pairs == ()


def test_counts_and_summary():
    hs = [human("h1"), human("h2", line=None, in_diff=False), human("h3", line=None)]
    c = pr_counts("t", "Type1_Direct", hs,
                  {"i1": "CONFIRMED", "i2": "PLAUSIBLE", "i3": "FABRICATED", "i4": "UNJUDGED"},
                  {"h1": "CAUGHT", "h2": "MISSED", "h3": "MISSED"},
                  relocated={"h3": 40}, evidence={"i1": {"found": True}})
    assert (c["h_all"], c["caught_all"], c["h_reachable"], c["judged"]) == (3, 1, 2, 3)
    s = summarise([c])
    assert s["recall"]["value"] == round(1 / 3, 4)
    assert s["recall_reachable"]["value"] == 0.5
    assert s["precision_strict"]["value"] == round(1 / 3, 4)
    assert s["precision_lenient"]["value"] == round(2 / 3, 4)
    assert s["unjudged"] == 1


def test_location_proxy_uses_range_distance_same_file_and_reachable_only():
    from carr.eval.metrics import location_hits
    issues = [issue("i1", line=20), issue("i2", file="b.py", line=10)]
    issues.append(Issue(id="i3", category="correctness", file="a.py", start_line=50, end_line=60,
                        description="d", evidence="e", sources=("correctness",)))
    hs = [human("near", line=24), human("far", line=40), human("inrange", line=55),
          human("other_file", file="c.py", line=10), human("gone", line=None),
          human("moved", line=None)]
    assert location_hits(issues, hs, {"moved": 18}, 5) == {"near", "inrange", "moved"}
    assert "far" in location_hits(issues, hs, {}, 20)


def test_paired_diff_cancels_shared_pr_difficulty():
    from carr.eval.metrics import paired_diff
    # Same PRs, B catches exactly one more comment in every PR: the paired CI excludes 0.
    a = [{"caught_all": k, "h_all": 10} for k in (0, 2, 5, 8)]
    b = [{"caught_all": k + 1, "h_all": 10} for k in (0, 2, 5, 8)]
    d = paired_diff(a, b, "recall")
    assert d["diff"] == 0.1 and d["ci"] == [0.1, 0.1] and d["p_b_better"] == 1.0
