"""Condition B on a small synthetic repo: each layer, the filters, and the budget rule."""

import subprocess
import textwrap

from carr.context.static_expansion import build_static, changed_lines
from carr.schema import PRInput

FILES = {
    "pkg/store.py": '''\
        from pkg.util import normalise


        def save(record, path):
            data = normalise(record)
            with open(path, "w") as f:
                f.write(data)
            return len(data)
        ''',
    "pkg/util.py": '''\
        def normalise(record):
            """Turn a record into text."""
            return str(record).strip()


        def unrelated_helper():
            return 1
        ''',
    "pkg/api.py": '''\
        from pkg.store import save


        def handle(request):
            n = save(request.body, request.path)
            return {"written": n}
        ''',
    "other/store_like.py": '''\
        def caller_of_other_save(x):
            return x.save()
        ''',
    "tests/test_store.py": '''\
        from pkg.store import save


        def test_save(tmp_path):
            assert save("a", tmp_path / "f") == 1
        ''',
}

DIFF = """diff --git a/pkg/store.py b/pkg/store.py
--- a/pkg/store.py
+++ b/pkg/store.py
@@ -4,3 +4,3 @@ def save(record, path):
 def save(record, path):
-    data = str(record)
+    data = normalise(record)
     with open(path, "w") as f:
"""


def make_repo(tmp_path):
    for rel, src in FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src))
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    return tmp_path


PR = PRInput(task_id="t__1", repo="o/r", title="t", description="", base_commit="x", diff=DIFF,
             changed_files=("pkg/store.py",))


def test_changed_lines_new_side():
    assert changed_lines(DIFF) == {"pkg/store.py": {5}}


def test_layers_filters_and_caller_ranking(tmp_path):
    b = build_static(PR, make_repo(tmp_path))
    got = {(s.path, s.source) for s in b.snippets}
    assert ("pkg/store.py", "enclosing") in got                  # whole changed function
    assert ("pkg/api.py", "caller") in got                       # imports pkg.store
    assert ("tests/test_store.py", "caller") in got              # tests count, ranked after
    assert not any(s.path == "other/store_like.py" for s in b.snippets)  # different `save`
    assert all(s.path != "pkg/util.py" or s.source == "callee" for s in b.snippets)
    assert not any("unrelated_helper" in s.text for s in b.snippets)
    assert b.condition == "B" and b.token_count > 0
    assert b.build_stats["used"] <= b.build_stats["budget"]


def test_callee_resolved_via_import(tmp_path):
    b = build_static(PR, make_repo(tmp_path))
    callee = [s for s in b.snippets if s.source == "callee"]
    assert [s.path for s in callee] == ["pkg/util.py"] and "def normalise" in callee[0].text


def test_budget_skips_whole_units_never_cuts(tmp_path):
    b = build_static(PR, make_repo(tmp_path), budget=60)
    assert b.build_stats["used"] <= 60
    skipped = sum(v["skipped_budget"] for v in b.build_stats["layers"].values())
    assert skipped >= 1
    for s in b.snippets:                                          # units are whole: start at a def
        assert s.text.lstrip().startswith(("def ", "class ", "@", "async def"))
    assert DIFF.rstrip("\n") in b.render()                        # diff always complete


def test_unit_already_shown_by_diff_is_dropped(tmp_path):
    # The whole function is new: the diff already shows all of it, so no enclosing snippet.
    repo = make_repo(tmp_path)
    (repo / "pkg/new.py").write_text("def brand_new(x):\n    y = x + 1\n    return y\n")
    diff = ("diff --git a/pkg/new.py b/pkg/new.py\n--- /dev/null\n+++ b/pkg/new.py\n"
            "@@ -0,0 +1,3 @@\n+def brand_new(x):\n+    y = x + 1\n+    return y\n")
    pr = PR.model_copy(update={"diff": diff, "changed_files": ("pkg/new.py",)})
    b = build_static(pr, repo)
    assert not any(s.source == "enclosing" for s in b.snippets)
    assert b.build_stats["layers"]["enclosing"]["in_diff"] == 1
