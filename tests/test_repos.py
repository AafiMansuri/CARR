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
