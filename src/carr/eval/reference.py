"""The judge's reference context: what the judge may use to check a claim.

Invariant 4: the judge never sees a condition's ContextBundle (that would let C's
retrieval vouch for C's own claims). Instead every PR gets the same construction rule,
applied by this code for every condition:

  full diff  +  the PR's final version of each file, line-numbered, in a +-WINDOW line
  window around every location cited by a pipeline issue or a human comment, and around
  every place an issue's quoted evidence is found in the repo (evidence.py).

The text for one PR can differ slightly between conditions (C's issues may cite files A's
never do), but the *rule* is identical and contains nothing retrieval produced. Files that
an issue cites but which don't exist are reported as missing: a strong fabrication signal.

Human comments on code that later changed ("outdated", line=None) have no line in the
final version. `relocate` looks for the code they were written on (the last lines of their
diff hunk) in the final file; if it is still there, exactly once, they get a window too.
Either way the judge prompt also shows the hunk itself (see judge.py).
"""

from dataclasses import dataclass
from pathlib import Path

from carr.eval.evidence import EvidenceResult, check_evidence
from carr.schema import HumanComment, Issue, PRInput
from carr.tokens import count_tokens

WINDOW = 30       # lines either side of a cited location
MAX_SPAN = 60     # cap on an issue's own range (models sometimes cite "lines 1-400")
ANCHOR_LINES = 3  # non-blank hunk lines that must match, in order, to relocate a comment
ANCHOR_CHARS = 30  # ...with at least this much text, so ")" / "return" can't match
SOLO_CHARS = 25   # fallback: the commented line alone, if this long and unique in the file


@dataclass(frozen=True)
class Reference:
    text: str
    token_count: int
    missing_files: tuple[str, ...]   # cited by an issue or comment, absent from the worktree
    relocated: dict[str, int]         # outdated comment_id -> line of its code in the final file
    evidence: dict[str, EvidenceResult]  # issue id -> evidence check


def safe_file(root: Path, rel: str) -> Path | None:
    """Resolve a model-supplied path inside the worktree, or None. Blocks '../' escapes."""
    root = root.resolve()
    p = (root / rel.lstrip("/")).resolve()
    return p if p.is_relative_to(root) and p.is_file() else None


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def relocate(comment: HumanComment, worktree: Path) -> int | None:
    """Line in the final file where an outdated comment's code now is, or None.

    The anchor is the last ANCHOR_LINES non-blank new-side lines of the hunk (the comment
    is on the hunk's last line), compared whitespace-insensitively and skipping blank lines.
    Only a unique match counts: two matches means we can't tell which one was meant."""
    body = [l for l in comment.diff_hunk.splitlines()[1:] if not l.startswith("\\")]
    if not body or body[-1].startswith("-"):
        return None  # comment on a removed line: that code is gone by definition
    anchor = [l[1:].strip() for l in body if not l.startswith("-") and l[1:].strip()][-ANCHOR_LINES:]
    if len(anchor) < ANCHOR_LINES or sum(map(len, anchor)) < ANCHOR_CHARS:
        return None
    path = safe_file(worktree, comment.file)
    if path is None:
        return None
    nonblank = [(n, l.strip()) for n, l in enumerate(path.read_text(errors="replace").splitlines(), 1)
                if l.strip()]
    texts = [t for _, t in nonblank]
    k = len(anchor)
    hits = [nonblank[j + k - 1][0] for j in range(len(texts) - k + 1) if texts[j:j + k] == anchor]
    if not hits and len(anchor[-1]) >= SOLO_CHARS:
        # Neighbours changed but the commented line itself may survive: unique match only.
        hits = [n for n, t in nonblank if t == anchor[-1]]
    return hits[0] if len(hits) == 1 else None


def cited_ranges(issues: list[Issue], comments: list[HumanComment], relocated: dict[str, int],
                 window: int = WINDOW, evidence: dict[str, EvidenceResult] | None = None
                 ) -> dict[str, list[tuple[int, int]]]:
    locs: dict[str, list[tuple[int, int]]] = {}
    for i in issues:
        end = min(i.end_line or i.start_line, i.start_line + MAX_SPAN)
        locs.setdefault(i.file, []).append((i.start_line - window, end + window))
        for file, line in (evidence or {}).get(i.id, EvidenceResult(False, False, ())).locations:
            locs.setdefault(file, []).append((line - window, line + window))
    for c in comments:
        line = c.line if c.line is not None else relocated.get(c.comment_id)
        if line is not None:
            locs.setdefault(c.file, []).append((line - window, line + window))
        else:
            locs.setdefault(c.file, [])  # still check the file exists
    return locs


def build_reference(pr: PRInput, worktree: Path, issues: list[Issue],
                    comments: list[HumanComment], window: int = WINDOW) -> Reference:
    parts = ["## Diff", "```diff", pr.diff.rstrip("\n"), "```",
             "\n## Repository code after the PR (line-numbered excerpts)"]
    missing: list[str] = []
    relocated = {c.comment_id: ln for c in comments
                 if c.line is None and (ln := relocate(c, worktree)) is not None}
    evidence = {i.id: check_evidence(i, worktree, pr.diff) for i in issues}
    for file, ranges in sorted(cited_ranges(issues, comments, relocated, window, evidence).items()):
        path = safe_file(worktree, file)
        if path is None:
            missing.append(file)
            parts.append(f"\n### {file}\n(This file does not exist in the repository after the PR.)")
            continue
        lines = path.read_text(errors="replace").splitlines()
        for a, b in merge_ranges(ranges):
            a, b = max(a, 1), min(b, len(lines))
            if a > b:
                continue  # cited line is past the end of the file
            body = "\n".join(f"{n:>5}  {lines[n - 1]}" for n in range(a, b + 1))
            parts += [f"\n### {file} (lines {a}-{b} of {len(lines)})", "```", body, "```"]
    text = "\n".join(parts)
    return Reference(text=text, token_count=count_tokens(text), missing_files=tuple(missing),
                     relocated=relocated, evidence=evidence)
