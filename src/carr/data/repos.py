"""Repo cache: one clone per repository, one worktree per PR.

Layout (both gitignored):
  repos/<owner>__<name>/      blobless clone: full history, file contents fetched lazily
  worktrees/<task_id>/        that PR's files = base commit + PR diff applied

Why a worktree per PR: one clone can only have one commit checked out. Worktrees share
the clone's history but each has its own folder and commit, so PRs from the same repo
can be read in parallel.

Why base + diff (not base alone): reviewers, tools, human comments, and Issue.start_line
all refer to the *new* side of the diff. The old code is still visible in the diff itself.

`checkout()` is idempotent: a marker file records what was prepared, so repeated calls
are cheap and a half-prepared worktree (e.g. after a crash) is rebuilt.

Integrity: the marker also stores a fingerprint of everything in the worktree that differs
from the base commit (see `fingerprint`). Every reuse recomputes it; any later edit (a bug,
a stray script, a tool that writes) means a mismatch and the worktree is rebuilt from
base commit + diff. So every condition provably reviews identical code, and each review
row records the fingerprint it saw.
"""

import hashlib
import re
import json
import shutil
import subprocess
import threading
from collections import defaultdict
from pathlib import Path

from carr.schema import PRRecord

REPOS_DIR = Path("repos")
WORKTREES_DIR = Path("worktrees")


class RepoError(RuntimeError):
    pass


# git worktree add/remove/prune are not safe to run concurrently on one clone. Builds of the
# same repo are serialised; reads of a ready worktree (the common case) don't take the lock.
_REPO_LOCKS: dict[str, threading.Lock] = defaultdict(threading.Lock)


def _git(*args: str, cwd: Path | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RepoError(f"git {' '.join(args)} failed in {cwd}: {r.stderr.strip()[:500]}")
    return r.stdout


def clone_dir(repo: str) -> Path:
    return REPOS_DIR / repo.replace("/", "__")  # owner__name avoids collisions across owners


def ensure_clone(repo: str, url: str) -> Path:
    """Clone once (blobless). Safe to call repeatedly. Not safe to call concurrently for
    the *same* repo, so prepare_repos.py parallelises across repos, never within one."""
    d = clone_dir(repo)
    if not (d / ".git").exists():
        REPOS_DIR.mkdir(exist_ok=True)
        _git("clone", "--quiet", "--filter=blob:none", "--no-checkout", url, str(d))
    return d


def _diff_hash(diff: str) -> str:
    return hashlib.sha256(diff.encode()).hexdigest()[:16]


_DIFF_HEADER = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.M)


def binary_paths(diff: str) -> list[str]:
    """Files whose diff section is binary. Datasets often store these without the full
    index line git needs, so they can't be applied; they're irrelevant to Python review."""
    heads = list(_DIFF_HEADER.finditer(diff))
    out = []
    for i, h in enumerate(heads):
        section = diff[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(diff)]
        if "GIT binary patch" in section or "\nBinary files " in section:
            out.append(h.group(2))
    return out


def _marker_path(task_id: str) -> Path:
    # Kept OUTSIDE the worktree so repo tools (list_dir, ripgrep) never see our files.
    return WORKTREES_DIR / f"{task_id}.ready.json"


def read_marker(task_id: str) -> dict:
    """What was prepared for this PR: key, apply method, skipped/rejected files, fingerprint."""
    return json.loads(_marker_path(task_id).read_text())


def fingerprint(wt: Path) -> str:
    """Hash of every way the worktree differs from its base commit: `git status` (modified,
    deleted, new files) plus the content of each listed file. Untouched files equal the base
    commit by git's own check, so this covers the whole tree except gitignored files."""
    out = _git("status", "--porcelain=v1", "-z", "--untracked-files=all", cwd=wt)
    h = hashlib.sha256(out.encode())
    entries = out.split("\0")
    k = 0
    while k < len(entries):
        e = entries[k]
        k += 1
        if not e:
            continue
        status, path = e[:2], e[3:]
        if "R" in status or "C" in status:
            k += 1  # renames/copies are followed by the original path
        f = wt / path
        h.update(path.encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest() if f.is_file() else b"<absent>")
    return h.hexdigest()[:16]


def _is_ready(wt: Path, marker: Path, key: dict) -> bool:
    if not (marker.exists() and wt.exists()):
        return False
    m = json.loads(marker.read_text())
    if m["key"] != key or "fingerprint" not in m:
        return False  # different commit/diff, or built before fingerprints existed
    if fingerprint(wt) != m["fingerprint"]:
        print(f"  WARNING: {wt.name} was modified after it was built; rebuilding")
        return False
    return True


def checkout(record: PRRecord) -> Path:
    """Return the path of a verified worktree holding this PR's post-change code.
    Builds (or rebuilds) it when missing, stale, or modified since it was built."""
    pr = record.input
    wt = WORKTREES_DIR / pr.task_id
    key = {"base_commit": pr.base_commit, "diff_sha": _diff_hash(pr.diff)}
    marker = _marker_path(pr.task_id)
    if _is_ready(wt, marker, key):
        return wt
    with _REPO_LOCKS[pr.repo]:
        if _is_ready(wt, marker, key):  # another thread built it while we waited
            return wt
        _build(record, wt, marker, key)
    return wt


def _build(record: PRRecord, wt: Path, marker: Path, key: dict) -> None:
    pr = record.input
    marker.unlink(missing_ok=True)

    clone = ensure_clone(pr.repo, record.repo_clone_url)
    if wt.exists():  # stale or half-built: remove and rebuild
        try:
            _git("worktree", "remove", "--force", str(wt.resolve()), cwd=clone)
        except RepoError:
            pass  # not registered (crashed mid-add); the rmtree below handles it
        shutil.rmtree(wt, ignore_errors=True)
    _git("worktree", "prune", cwd=clone)

    WORKTREES_DIR.mkdir(exist_ok=True)
    _git("worktree", "add", "--quiet", "--detach", str(wt.resolve()), pr.base_commit, cwd=clone)

    skipped = binary_paths(pr.diff)
    excludes = [f"--exclude={p}" for p in skipped]
    patch = WORKTREES_DIR / f"{pr.task_id}.diff"
    patch.write_text(pr.diff)
    rejected: list[str] = []
    try:
        try:
            _git("apply", "--whitespace=nowarn", *excludes, str(patch.resolve()), cwd=wt)
            method = "apply"
        except RepoError:
            # Base drifted slightly from what the diff expects: 3-way merge using the blob ids
            # recorded in the diff's index lines (fetched lazily from the blobless clone).
            _git("checkout", "--quiet", "--", ".", cwd=wt)
            try:
                _git("apply", "--3way", "--whitespace=nowarn", *excludes, str(patch.resolve()), cwd=wt)
                method = "3way"
            except RepoError:
                rejected = _apply_with_rejects(wt, patch, excludes)
                method = "partial"
    finally:
        patch.unlink(missing_ok=True)

    # Written last: its presence means "fully prepared". Records how, for transparency.
    marker.write_text(json.dumps({"key": key, "method": method, "skipped_binary": skipped,
                                  "rejected_files": rejected, "fingerprint": fingerprint(wt)}))


def _apply_with_rejects(wt: Path, patch: Path, excludes: list[str]) -> list[str]:
    """Last resort: apply every hunk that fits and collect the files with rejected hunks.
    Allowed only when no Python file is affected, so code the tools read is never wrong.
    Reviewers still see the full original diff; only repo reads of these files are stale."""
    _git("reset", "--quiet", "--hard", cwd=wt)
    subprocess.run(["git", "apply", "--reject", "--whitespace=nowarn", *excludes,
                    str(patch.resolve())], cwd=wt, capture_output=True, text=True)
    rej = sorted(str(p.relative_to(wt))[: -len(".rej")] for p in wt.rglob("*.rej"))
    for p in wt.rglob("*.rej"):
        p.unlink()
    if not rej or any(f.endswith(".py") for f in rej):
        raise RepoError(f"diff does not apply to {wt.name}; rejected: {rej or 'unknown'}")
    return rej
