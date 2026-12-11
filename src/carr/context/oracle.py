"""Diagnostic "O": oracle context. NOT a fourth condition; dev set only.

Question it answers: if retrieval were perfect, would the reviewer catch more of what humans
flagged? The bundle holds the code around where the human reviewers actually commented, so
it is built from the ANSWER KEY. No real system has this at review time, which is why the
result is an upper bound on what any retrieval could add, never a setup to compare fairly
with A, B and C (it also hints where to look, so any gain is optimistic).

Design (approved Dec 7):
  - Only comments whose code still exists in the reviewed version ("reachable": GitHub's
    line, else relocated from the diff hunk). Comments on deleted code cannot be served;
    compare reachable recall.
  - Per comment, the enclosing function/class in the final file (same rule and size limits
    as B's enclosing layer, via static_expansion), else a +/- WINDOW-line window
    (non-Python files, module-level code).
  - Same extra-context budget as B and C (6,000 tokens), whole units, in comment order.
  - Diff lines ARE allowed (unlike B's coverage filter and C's rule): most comments sit on
    changed lines, and the point is "the code the human was looking at".

Ground truth is read here and in the runner only; the review graph never sees it (the
runner passes finished bundles in via RunContext).
"""

from pathlib import Path

from carr.context.static_expansion import (BUDGET_TOKENS, ENCLOSING_MAX_LINES, ENCLOSING_WINDOW,
                                           Repo, Unit, _unit_for)
from carr.eval.reference import relocate
from carr.schema import ContextBundle, PRRecord, Snippet
from carr.tokens import count_tokens

WINDOW = 20


def _file_lines(worktree: Path, rel: str) -> list[str] | None:
    p = (worktree / rel).resolve()
    if not p.is_file() or worktree.resolve() not in p.parents:
        return None
    return p.read_text(errors="replace").splitlines()


def comment_units(record: PRRecord, worktree: Path, repo: Repo) -> tuple[list[Unit], dict]:
    """One or two units per reachable comment (two when a long definition is cut to header
    + window), in comment order. Also returns counts for build_stats."""
    units, stats = [], {"comments": 0, "reachable": 0, "enclosing": 0, "window": 0, "missing_file": 0}
    for c in record.truth.comments:
        stats["comments"] += 1
        line = c.line if c.line is not None else relocate(c, worktree)
        if line is None:
            continue
        stats["reachable"] += 1
        lines = _file_lines(worktree, c.file)
        if lines is None:
            stats["missing_file"] += 1
            continue
        line = min(max(line, 1), len(lines))
        f = repo.py(c.file)
        d = f.innermost(line) if f is not None else None
        if d is not None:
            units += _unit_for(f, d, {line}, ENCLOSING_MAX_LINES, ENCLOSING_WINDOW, "oracle",
                               f"enclosing {c.comment_id}")
            stats["enclosing"] += 1
        else:
            units.append(Unit(c.file, max(line - WINDOW, 1), min(line + WINDOW, len(lines)),
                              "oracle", f"window {c.comment_id}"))
            stats["window"] += 1
    return units, stats


def _merge(units: list[Unit]) -> list[Unit]:
    """Union overlapping or adjacent ranges per file."""
    out: list[Unit] = []
    for u in sorted(units, key=lambda u: (u.path, u.start)):
        if out and out[-1].path == u.path and u.start <= out[-1].end + 1:
            prev = out[-1]
            out[-1] = Unit(prev.path, prev.start, max(prev.end, u.end), prev.source, prev.reason)
        else:
            out.append(u)
    return out


def _cost(lines: list[str], u: Unit) -> int:
    """Tokens of exactly what ContextBundle.render() adds for this snippet."""
    text = "\n".join(lines[u.start - 1:u.end])
    return count_tokens(f"\n### {u.path} (lines {u.start}-{u.end})\n```python\n{text}\n```")


def build_oracle(record: PRRecord, worktree: Path, budget: int = BUDGET_TOKENS) -> ContextBundle:
    repo = Repo(worktree)
    units, stats = comment_units(record, worktree, repo)
    chosen: list[Unit] = []
    used, skipped = 0, 0
    files: dict[str, list[str]] = {}
    for u in dict.fromkeys(units):                      # dedupe, keep comment order
        if any(c.path == u.path and c.start <= u.start and u.end <= c.end for c in chosen):
            continue                                     # already inside a chosen unit
        files.setdefault(u.path, _file_lines(worktree, u.path))
        trial = _merge([*chosen, u])
        cost = sum(_cost(files[x.path], x) for x in trial)
        if cost > budget:
            skipped += 1
            continue
        chosen, used = trial, cost
    snippets = tuple(Snippet(path=u.path, start_line=u.start, end_line=u.end,
                             text="\n".join(files[u.path][u.start - 1:u.end]),
                             source="oracle", reason=u.reason) for u in chosen)
    draft = ContextBundle(condition="O", diff=record.input.diff, snippets=snippets, token_count=0,
                          build_stats={"budget": budget, "used": used, "skipped_budget": skipped,
                                       **stats})
    return draft.model_copy(update={"token_count": count_tokens(draft.render())})
