"""Mechanical evidence check: does the code an issue quotes as `evidence` really exist?

Two uses, both pure code and identical for every condition:
  1. Metric: evidence_found_rate (decision 3). A quote that exists nowhere is a strong,
     judge-free sign the reviewer invented code.
  2. Judge context: where the quote is found in the repo, the reference context gets a
     window there too, so the judge can check claims that depend on code away from the
     issue's cited line (likely in condition C). This uses only the issue's own text, never
     the condition's bundle, so invariant 4 holds.

Matching is deliberately forgiving about format and strict about content: each non-blank
evidence line must appear (as a substring, whitespace-trimmed) in order, within a short
span of a file or of the diff. "..." lines and diff markers (+/-) are ignored.

Search uses `git grep --untracked`: no extra dependency, searches exactly the worktree's
files (including files the PR added), respects .gitignore.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

from carr.schema import Issue

MIN_CHARS = 15        # evidence shorter than this is too generic to place in the repo
MAX_LOCATIONS = 3     # more matches than this = ambiguous, no windows added
MAX_FILES = 20        # candidate files checked per issue


@dataclass(frozen=True)
class EvidenceResult:
    found: bool                                # in the diff or anywhere in the worktree
    in_diff: bool
    locations: tuple[tuple[str, int], ...]     # (file, first matched line); empty if ambiguous


def needles(evidence: str) -> list[str]:
    out = []
    for line in evidence.splitlines():
        if line[:1] in "+-" and line[:2] not in ("++", "--"):
            line = line[1:]  # copied from the diff with its marker
        t = line.strip()
        if len(t) >= 2 and t not in ("...", "…"):
            out.append(t)
    return out


def match_starts(ns: list[str], lines: list[str]) -> list[int]:
    """0-based indices where all needles match in order within a span of 2*len+5 lines."""
    if not ns:
        return []
    span = 2 * len(ns) + 5
    starts = []
    for s, line in enumerate(lines):
        if ns[0] not in line:
            continue
        j, ok = s + 1, True
        for n in ns[1:]:
            while j < len(lines) and j - s < span and n not in lines[j]:
                j += 1
            if j >= len(lines) or j - s >= span:
                ok = False
                break
            j += 1
        if ok:
            starts.append(s)
    return starts


def _diff_lines(diff: str) -> list[str]:
    return [l[1:] for l in diff.splitlines()
            if l[:1] in "+- " and not l.startswith(("+++", "---"))]


def _candidate_files(worktree: Path, needle: str) -> list[str]:
    r = subprocess.run(["git", "grep", "-F", "-l", "--untracked", "-I", "-e", needle],
                       cwd=worktree, capture_output=True, text=True)
    return r.stdout.splitlines()[:MAX_FILES]  # exit code 1 = no match; that's fine


def check_evidence(issue: Issue, worktree: Path, diff: str) -> EvidenceResult:
    ns = needles(issue.evidence)
    if not ns:
        return EvidenceResult(found=False, in_diff=False, locations=())
    in_diff = bool(match_starts(ns, _diff_lines(diff)))
    locs: list[tuple[str, int]] = []
    for rel in _candidate_files(worktree, max(ns, key=len)):
        text = (worktree / rel).read_text(errors="replace").splitlines()
        locs += [(rel, s + 1) for s in match_starts(ns, text)]
    found = in_diff or bool(locs)
    if sum(map(len, ns)) < MIN_CHARS or len(locs) > MAX_LOCATIONS:
        locs = []  # too generic / ambiguous to say *where*; `found` still counts
    return EvidenceResult(found=found, in_diff=in_diff, locations=tuple(locs))
