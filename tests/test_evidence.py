"""Evidence check: format-tolerant, content-strict, ordered within a short span."""

import subprocess

from carr.eval.evidence import check_evidence, match_starts, needles
from carr.schema import Issue


def issue(evidence, file="a.py"):
    return Issue(id="correctness-1", category="correctness", file=file, start_line=1,
                 description="d", evidence=evidence, sources=("correctness",))


def test_needles_strip_markers_blanks_and_ellipsis():
    assert needles("+    x = load(p)\n\n...\n-    return x") == ["x = load(p)", "return x"]


def test_match_starts_requires_order_and_short_span():
    lines = ["a = 1", "b = 2", "c = 3"] + ["pad"] * 20 + ["d = 4"]
    assert match_starts(["a = 1", "c = 3"], lines) == [0]
    assert match_starts(["c = 3", "a = 1"], lines) == []          # wrong order
    assert match_starts(["a = 1", "d = 4"], lines) == []          # too far apart


def test_check_evidence_in_repo_other_file_and_missing(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "a.py").write_text("import utils\n")
    (tmp_path / "utils.py").write_text("def load(path: Path) -> bytes:\n    return path.read_bytes()\n")
    e = check_evidence(issue("def load(path: Path) -> bytes:"), tmp_path, "+import utils\n")
    assert e.found and not e.in_diff and e.locations == (("utils.py", 1),)
    e = check_evidence(issue("def load(path: str) -> str:"), tmp_path, "")
    assert not e.found
    e = check_evidence(issue("import utils"), tmp_path, "+import utils\n")
    assert e.found and e.in_diff and e.locations == ()             # too short to place
