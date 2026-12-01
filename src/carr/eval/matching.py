"""One-to-one matching of pipeline issues to human comments, from *verified* judge matches.

Done by code, not by the judge, so the rule is explicit, deterministic and the same for
every condition. Rule:
  among verified (issue, comment) pairs, choose a one-to-one assignment that maximises
  the number of matched pairs: each human comment is caught at most once and each issue
  gets credit for at most one comment. Ties are broken by same file > line distance >
  word overlap, scaled so a tie-break can never trade away a match.

An issue with verified matches that loses every one of them to other issues is DUPLICATE:
correct, but restating a concern another issue already got credit for. Without one-to-one,
three issues saying the same thing would count as three hits and inflate precision.

Run once on `consolidated` and once on the `final` subset: after critique drops an issue, a
duplicate of it can take over its human comment, which is the correct behaviour.
"""

import re
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from carr.schema import HumanComment, Issue

TIE_SCALE = 1e-3  # total tie bonus stays < 1 (one extra match) for < 1000 pairs


@dataclass(frozen=True)
class MatchResult:
    issue_status: dict[str, str]     # CONFIRMED | DUPLICATE | PLAUSIBLE | FABRICATED | UNJUDGED
    human_status: dict[str, str]     # CAUGHT | MISSED
    pairs: tuple[tuple[str, str], ...]  # (issue_id, comment_id)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def tie_break(issue: Issue, comment: HumanComment, comment_line: int | None) -> float:
    """In [0, 1]. Only ever decides between assignments with the same number of matches."""
    score = 0.0
    if issue.file == comment.file:
        score += 0.5
        if comment_line is not None:
            score += 0.3 / (1 + abs(issue.start_line - comment_line) / 10)
    a, b = _words(issue.description), _words(comment.body)
    if a and b:
        score += 0.2 * len(a & b) / len(a | b)
    return score


def match_pr(issues: list[Issue], comments: list[HumanComment], judgments: dict[str, dict],
             relocated: dict[str, int] | None = None,
             subset: set[str] | None = None) -> MatchResult:
    """judgments: issue_id -> judgment row (needs `label`, `matches`).
    subset: only these issue ids take part (e.g. the post-critique `final` list)."""
    relocated = relocated or {}
    pool = [i for i in issues if subset is None or i.id in subset]
    by_c = {c.comment_id: c for c in comments}
    cands = [(i, by_c[cid]) for i in pool for cid in judgments[i.id]["matches"] if cid in by_c]

    pairs: list[tuple[str, str]] = []
    if cands:
        rows = list(dict.fromkeys(i.id for i, _ in cands))
        cols = list(dict.fromkeys(c.comment_id for _, c in cands))
        w = np.zeros((len(rows), len(cols)))
        for i, c in cands:
            line = c.line if c.line is not None else relocated.get(c.comment_id)
            w[rows.index(i.id), cols.index(c.comment_id)] = 1 + TIE_SCALE * tie_break(i, c, line)
        r_idx, c_idx = linear_sum_assignment(w, maximize=True)
        pairs = [(rows[r], cols[c]) for r, c in zip(r_idx, c_idx) if w[r, c] > 0]

    matched = {i for i, _ in pairs}
    issue_status = {}
    for i in pool:
        label = judgments[i.id]["label"]
        if i.id in matched:
            issue_status[i.id] = "CONFIRMED"
        elif label == "CONFIRMED":
            issue_status[i.id] = "DUPLICATE"
        else:
            issue_status[i.id] = label
    caught = {c for _, c in pairs}
    human_status = {c.comment_id: "CAUGHT" if c.comment_id in caught else "MISSED" for c in comments}
    return MatchResult(issue_status=issue_status, human_status=human_status, pairs=tuple(pairs))
