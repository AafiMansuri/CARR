from carr.data.repos import binary_paths

DIFF = """diff --git a/src/app.py b/src/app.py
index 111..222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1 +1 @@
-x = 1
+x = 2
diff --git a/docs/img.png b/docs/img.png
new file mode 100644
index 0000000..abc
Binary files /dev/null and b/docs/img.png differ
diff --git a/docs/b.png b/docs/b.png
index 333..444 100644
GIT binary patch
literal 10
"""


def test_binary_paths_detects_both_formats_and_ignores_text():
    assert binary_paths(DIFF) == ["docs/img.png", "docs/b.png"]


def test_fingerprint_detects_edits_new_and_deleted_files(tmp_path):
    import subprocess
    from carr.data.repos import fingerprint

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("y = 2\n")
    git("add", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")

    (tmp_path / "a.py").write_text("x = 2\n")          # "the PR diff"
    built = fingerprint(tmp_path)
    assert fingerprint(tmp_path) == built               # stable when nothing changes

    (tmp_path / "a.py").write_text("x = 3\n")           # file the diff touched, edited again
    assert fingerprint(tmp_path) != built
    (tmp_path / "a.py").write_text("x = 2\n")
    assert fingerprint(tmp_path) == built               # content-based, not timestamp-based

    (tmp_path / "new.py").write_text("z\n")             # stray new file
    assert fingerprint(tmp_path) != built
    (tmp_path / "new.py").unlink()
    (tmp_path / "b.py").unlink()                        # untouched file deleted
    assert fingerprint(tmp_path) != built
