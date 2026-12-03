"""Judge tests: reference-context rules and the code-side normalisation of judge replies.
No API calls."""

from types import SimpleNamespace

from carr.eval.judge import (IssueJudgment, JudgeItem, JudgeReply, Match, blind_order, judge_pr,
                             normalise, quote_found)
from carr.eval.reference import build_reference, merge_ranges, safe_file
from carr.schema import GroundTruth, HumanComment, Issue, PRInput, PRRecord

PR = PRInput(task_id="t__1", repo="o/r", title="Fix", description="", base_commit="abc",
             diff="+x = 1\n", changed_files=("a.py",))


def issue(id_, file="a.py", line=5):
    return Issue(id=id_, category=id_.split("-")[0], file=file, start_line=line,
                 description=f"desc {id_}", evidence="x = 1", sources=(id_.split("-")[0],))


def human(cid, line=5):
    return HumanComment(comment_id=cid, body="b", file="a.py", line=line, is_in_diff=True,
                        diff_hunk="@@ -1,2 +1,3 @@\n a\n+x = 1")


def test_merge_ranges_joins_overlaps_and_neighbours():
    assert merge_ranges([(10, 20), (1, 5), (6, 8), (30, 40), (35, 50)]) == [(1, 8), (10, 20), (30, 50)]


def test_safe_file_blocks_escape(tmp_path):
    (tmp_path / "a.py").write_text("x\n")
    assert safe_file(tmp_path, "a.py") is not None
    assert safe_file(tmp_path, "../etc/passwd") is None
    assert safe_file(tmp_path, "nope.py") is None


def test_reference_windows_numbered_and_missing_files(tmp_path):
    (tmp_path / "a.py").write_text("\n".join(f"line{n}" for n in range(1, 101)) + "\n")
    ref = build_reference(PR, tmp_path, [issue("correctness-1", line=50), issue("integration-1", "ghost.py")],
                          [human("c_1", line=None)], window=2)
    assert "   48  line48" in ref.text and "   52  line52" in ref.text and "line53" not in ref.text
    assert ref.missing_files == ("ghost.py",)


def test_blind_order_sorts_by_location_not_specialist():
    ordered = blind_order([issue("maintainability-1", line=1), issue("correctness-1", line=9)])
    assert [i.id for i in ordered] == ["maintainability-1", "correctness-1"]


def M(hid, quote="please handle the empty case"):
    return Match(id=hid, quote=quote)


def test_quote_found_is_lenient_on_format_strict_on_content():
    body = "Please handle the `None` case here,\nit crashes."
    assert quote_found("please handle the none case", body)
    assert not quote_found("handle the", body)                       # too short to carry a concern
    assert not quote_found("this is fragile and may break", body)    # not in the comment
    assert quote_found("missing?", "`x` missing?") is False          # 1 word < whole comment (2)
    assert quote_found("x missing?", "`x` missing?")


def test_normalise_enforces_rules():
    reply = JudgeReply(items=[
        JudgeItem(id="I1", reason="r", label="CONFIRMED", matches=[M("H1"), M("H9")]),
        JudgeItem(id="I2", reason="r", label="CONFIRMED", matches=[M("H1", "invented words here")]),
        JudgeItem(id="I3", reason="r", label="PLAUSIBLE", matches=[M("H1")]),     # stray match
        JudgeItem(id="I3", reason="dup", label="FABRICATED", matches=[]),
        JudgeItem(id="I8", reason="r", label="PLAUSIBLE", matches=[]),
    ])
    got, errors = normalise(reply, {"I1": "c-1", "I2": "c-2", "I3": "c-3"}, {"H1": "c_1"},
                            {"c_1": "Please handle the empty case in parse()."})
    by = {j.issue_id: j for j in got}
    assert by["c-1"].label == "CONFIRMED" and by["c-1"].matches == ("c_1",)
    assert by["c-2"].label == "PLAUSIBLE"                      # quote not found -> downgraded
    assert any("quote not in comment" in n for n in by["c-2"].notes)
    assert by["c-3"].label == "PLAUSIBLE" and by["c-3"].matches == ()
    assert len(errors) == 2                                    # duplicate + unknown id


def test_normalise_moves_quote_filed_under_wrong_id():
    bodies = {"c_1": "Please handle the empty case in parse().",
              "c_2": "if you invert this check and throw, the rest can be de-indented",
              "c_3": "Please handle the empty case in parse()."}   # same text as c_1
    reply = JudgeReply(items=[
        JudgeItem(id="I1", reason="r", label="CONFIRMED",
                  matches=[M("H1", "invert this check and throw")]),   # words are from H2
        JudgeItem(id="I2", reason="r", label="CONFIRMED",
                  matches=[M("H2", "handle the empty case in parse")]),  # ambiguous: c_1 or c_3
    ])
    got, _ = normalise(reply, {"I1": "i-1", "I2": "i-2"}, {"H1": "c_1", "H2": "c_2", "H3": "c_3"},
                       bodies)
    by = {j.issue_id: j for j in got}
    assert by["i-1"].matches == ("c_2",) and any("moved to c_2" in n for n in by["i-1"].notes)
    assert by["i-2"].matches == () and by["i-2"].label == "PLAUSIBLE"   # not guessed


from carr.eval.judge import CheckReply, Claim
from carr.llm.client import LLMError


class FakeJudgeClient:
    def __init__(self, replies):
        self.replies, self.run_ids = list(replies), []

    def call(self, model, messages, *, run_id, schema, **kw):
        self.run_ids.append(run_id)
        if schema is CheckReply:
            return SimpleNamespace(parsed=CheckReply(claims=[]), cost_usd=0.001, input_tokens=10)
        return SimpleNamespace(parsed=self.replies.pop(0), cost_usd=0.01, input_tokens=100)


def test_skipped_issue_retried_then_unjudged(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    rec = PRRecord(input=PR, truth=GroundTruth(difficulty="Type1_Direct", comments=(human("c_1"),)),
                   repo_clone_url="u")
    only_first = JudgeReply(items=[JudgeItem(id="I1", reason="r", label="PLAUSIBLE", matches=[])])
    client = FakeJudgeClient([only_first, only_first, only_first])
    row = judge_pr(client, "debug", rec, tmp_path, [issue("correctness-1", line=1), issue("correctness-2", line=2)])
    assert client.run_ids == ["judge", "judge-s2", "judge-retry1", "check"]   # 2 samples + retry; UNJUDGED not checked
    assert [j["label"] for j in row["judgments"]] == ["PLAUSIBLE", "UNJUDGED"]   # never silently PLAUSIBLE
    assert IssueJudgment(**row["judgments"][1]).issue_id == "correctness-2"


# ---------------------------------------------------------------- v4: hunks, relocation, verifier
from carr.eval.judge import VerifyReply, hunk_scope
from carr.eval.reference import relocate

HUNK = "@@ -10,3 +10,4 @@ def parse(\n     a = load_config(path)\n     b = validate(a, strict)\n+    c = transform(b)\n     return c"


def outdated(cid="c_9", hunk=HUNK, file="a.py"):
    return HumanComment(comment_id=cid, body="Please handle the empty case here.", file=file,
                        line=None, is_in_diff=True, diff_hunk=hunk)


def test_hunk_scope_reads_enclosing_function():
    assert hunk_scope(HUNK) == "def parse("
    assert hunk_scope("@@ -1 +1 @@\n-x\n+y") == ""


def test_relocate_unique_match_only(tmp_path):
    code = "def parse(path):\n    a = load_config(path)\n\n    b = validate(a, strict)\n    c = transform(b)\n    return c\n"
    (tmp_path / "a.py").write_text(code)
    assert relocate(outdated(), tmp_path) == 6                       # blank line skipped
    (tmp_path / "a.py").write_text(code + code)
    assert relocate(outdated(), tmp_path) is None                    # ambiguous
    (tmp_path / "a.py").write_text("unrelated = 1\n")
    assert relocate(outdated(), tmp_path) is None                    # code is gone
    assert relocate(outdated(hunk=HUNK + "\n-    removed_line()"), tmp_path) is None


class PairFake:
    """Proposer confirms I1 against both humans; verifier accepts only c_1."""

    def __init__(self):
        self.verify_calls = 0

    def call(self, model, messages, *, run_id, schema, **kw):
        if schema is CheckReply:
            return SimpleNamespace(parsed=CheckReply(claims=[]), cost_usd=0.001, input_tokens=10)
        if schema is VerifyReply:
            self.verify_calls += 1
            ok = "c_1-body" in messages[1]["content"]
            return SimpleNamespace(parsed=VerifyReply(human_asks="h", issue_asks="i", same_change=ok),
                                   cost_usd=0.001, input_tokens=10)
        reply = JudgeReply(items=[JudgeItem(id="I1", reason="r", label="CONFIRMED",
                                            matches=[M("H1", "c_1-body"), M("H2", "c_2-body")])])
        return SimpleNamespace(parsed=reply, cost_usd=0.01, input_tokens=100)


def test_verifier_removes_unverified_matches(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    hs = tuple(HumanComment(comment_id=c, body=f"{c}-body", file="a.py", line=1, is_in_diff=True)
               for c in ("c_1", "c_2"))
    rec = PRRecord(input=PR, truth=GroundTruth(difficulty="Type1_Direct", comments=hs), repo_clone_url="u")
    client = PairFake()
    j = judge_pr(client, "debug", rec, tmp_path, [issue("correctness-1", line=1)])["judgments"][0]
    assert client.verify_calls == 2
    assert j["label"] == "CONFIRMED" and j["matches"] == ("c_1",) and j["proposed"] == ("c_1", "c_2")


def test_merge_pools_matches_and_falls_back_to_sample_label():
    from carr.eval.judge import apply_verifications, merge_samples
    s1 = {"c-1": IssueJudgment(issue_id="c-1", label="FABRICATED")}
    s2 = {"c-1": IssueJudgment(issue_id="c-1", label="CONFIRMED", matches=("c_7",))}
    m = merge_samples([s1, s2], ["c-1", "c-2"])
    assert m["c-1"].label == "CONFIRMED" and m["c-1"].matches == ("c_7",)
    assert m["c-1"].sample_labels == ("FABRICATED", "CONFIRMED")
    assert m["c-2"].label == "UNJUDGED"
    from carr.eval.judge import Verification
    rejected = apply_verifications(m["c-1"], [Verification(comment_id="c_7", same_change=False)])
    assert rejected.label == "FABRICATED" and rejected.matches == () and rejected.proposed == ("c_7",)


# ---------------------------------------------------------------- v7: claim check
class CheckFake:
    """Proposer: I1 CONFIRMED vs H1, I2 PLAUSIBLE, I3 PLAUSIBLE. Verifier accepts.
    Checker: one false claim for every issue except the one at line 3, whose call fails."""

    def call(self, model, messages, *, run_id, schema, **kw):
        if schema is CheckReply:
            if "(line 3)" in messages[1]["content"]:
                raise LLMError("boom")
            return SimpleNamespace(parsed=CheckReply(claims=[
                Claim(claim="x is never set", why="line 1 sets it", status="false"),
                Claim(claim="it is a module", why="shown", status="correct")]),
                cost_usd=0.001, input_tokens=10)
        if schema is VerifyReply:
            return SimpleNamespace(parsed=VerifyReply(human_asks="h", issue_asks="i", same_change=True),
                                   cost_usd=0.001, input_tokens=10)
        reply = JudgeReply(items=[
            JudgeItem(id="I1", reason="r", label="CONFIRMED", matches=[M("H1", "c_1-body")]),
            JudgeItem(id="I2", reason="r", label="PLAUSIBLE", matches=[]),
            JudgeItem(id="I3", reason="r", label="PLAUSIBLE", matches=[])])
        return SimpleNamespace(parsed=reply, cost_usd=0.01, input_tokens=100)


def test_claim_check_sets_labels(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\ny = 2\nz = 3\n")
    hs = (HumanComment(comment_id="c_1", body="c_1-body", file="a.py", line=1, is_in_diff=True),)
    rec = PRRecord(input=PR, truth=GroundTruth(difficulty="Type1_Direct", comments=hs), repo_clone_url="u")
    issues = [issue("correctness-1", line=1), issue("correctness-2", line=2), issue("correctness-3", line=3)]
    row = judge_pr(CheckFake(), "debug", rec, tmp_path, issues)
    by = {j["issue_id"]: j for j in row["judgments"]}
    assert by["correctness-1"]["label"] == "CONFIRMED"                 # matched: rubric wins
    assert by["correctness-1"]["check"]["label"] == "FABRICATED"       # ...but recorded
    assert by["correctness-2"]["label"] == "FABRICATED"                # proposer said PLAUSIBLE
    assert by["correctness-3"]["label"] == "UNJUDGED"                  # failed check, never silent
    assert any("check" in e for e in row["errors"])
