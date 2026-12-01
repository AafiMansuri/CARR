"""Metrics from matched results. Pure code; definitions are part of the report.

Per PR we count, then pool over PRs ("micro" averages: every human comment / issue weighs
the same). Per-PR mean recall ("macro") is also reported because a few PRs with many
comments can dominate pooled recall.

  recall            caught / human comments
  recall_reachable  same, only comments whose code is still in the reviewed version
                    (line present in the final PR, or relocated): what a reviewer of the
                    final diff could possibly have caught
  recall by PR type and by is_in_diff
  precision_strict  CONFIRMED / judged issues  (credit only for human-raised concerns)
  precision_lenient (CONFIRMED + DUPLICATE + PLAUSIBLE) / judged  (credit for anything correct)
  fabrication_rate  FABRICATED / judged
  duplicate_rate    DUPLICATE / judged
  evidence_found    issues whose quoted evidence exists in the diff or repo / issues
  UNJUDGED issues are excluded from precision denominators and counted separately.

  proxy_recall_k    judge-free cross-check: share of reachable comments with some issue in
                    the same file within k lines (k = 5, 10, 20). Ignores meaning, rewards
                    volume; used only to check that judge-based conclusions point the same way.

95% CIs: percentile bootstrap over PRs (resample PRs with replacement, recompute the pooled
ratio). PRs are the unit we sampled, so they are the unit we resample.
"""

from collections import Counter

import numpy as np

BOOTSTRAP = 2000
SEED = 6180
PROXY_KS = (5, 10, 20)


def comment_line(comment, relocated: dict) -> int | None:
    """Where a comment sits in the reviewed (final) code, or None if its code is gone."""
    return comment.line if comment.line is not None else relocated.get(comment.comment_id)


def location_hits(issues, comments, relocated: dict, k: int) -> set[str]:
    """Comment ids with an issue in the same file within k lines (distance to the issue's range)."""
    hits = set()
    for c in comments:
        line = comment_line(c, relocated)
        if line is None:
            continue
        for i in issues:
            if i.file != c.file:
                continue
            lo, hi = i.start_line, i.end_line or i.start_line
            if (0 if lo <= line <= hi else min(abs(line - lo), abs(line - hi))) <= k:
                hits.add(c.comment_id)
                break
    return hits


def pr_counts(task_id: str, difficulty: str, comments, issue_status: dict, human_status: dict,
              relocated: dict, evidence: dict, issues=None) -> dict:
    """issues: the Issue objects behind issue_status (needed for the location proxy)."""
    c = Counter()
    c["issues"] = len(issue_status)
    for s in issue_status.values():
        c[s.lower()] += 1
    c["judged"] = c["issues"] - c["unjudged"]
    c["evidence_found"] = sum(evidence.get(i, {}).get("found", False) for i in issue_status)
    for h in comments:
        hit = human_status[h.comment_id] == "CAUGHT"
        reachable = h.line is not None or h.comment_id in relocated
        for group in ("all", "in_diff" if h.is_in_diff else "out_diff",
                      *(["reachable"] if reachable else [])):
            c[f"h_{group}"] += 1
            c[f"caught_{group}"] += hit
    if issues is not None:
        for k in PROXY_KS:
            c[f"proxy{k}_hit"] = len(location_hits(issues, comments, relocated, k))
    return {"task_id": task_id, "difficulty": difficulty, **c}


RATIOS = {
    "recall": ("caught_all", "h_all"),
    "recall_reachable": ("caught_reachable", "h_reachable"),
    "recall_in_diff": ("caught_in_diff", "h_in_diff"),
    "recall_out_diff": ("caught_out_diff", "h_out_diff"),
    "precision_strict": ("confirmed", "judged"),
    "precision_lenient": (("confirmed", "duplicate", "plausible"), "judged"),
    "fabrication_rate": ("fabricated", "judged"),
    "duplicate_rate": ("duplicate", "judged"),
    "evidence_found": ("evidence_found", "issues"),
    **{f"proxy_recall_{k}": (f"proxy{k}_hit", "h_reachable") for k in PROXY_KS},
}


def _sum(rows: list[dict], key) -> np.ndarray:
    keys = key if isinstance(key, tuple) else (key,)
    return np.array([sum(r.get(k, 0) for k in keys) for r in rows], dtype=float)


def _ratio_ci(num: np.ndarray, den: np.ndarray, rng) -> dict:
    if den.sum() == 0:
        return {"value": None, "ci": None, "n": 0}
    idx = rng.integers(0, len(num), size=(BOOTSTRAP, len(num)))
    nb, db = num[idx].sum(1), den[idx].sum(1)
    boots = nb[db > 0] / db[db > 0]
    return {"value": round(float(num.sum() / den.sum()), 4),
            "ci": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
            "n": int(den.sum())}


def summarise(rows: list[dict]) -> dict:
    rng = np.random.default_rng(SEED)
    out = {"n_prs": len(rows), "issues_per_pr": round(float(_sum(rows, "issues").mean()), 2) if rows else None,
           "unjudged": int(_sum(rows, "unjudged").sum())}
    for name, (num, den) in RATIOS.items():
        out[name] = _ratio_ci(_sum(rows, num), _sum(rows, den), rng)
    per_pr = [r["caught_all"] / r["h_all"] for r in rows if r.get("h_all")]
    out["recall_per_pr_mean"] = round(float(np.mean(per_pr)), 4) if per_pr else None
    out["recall_by_type"] = {
        t: _ratio_ci(_sum(sub, "caught_all"), _sum(sub, "h_all"), rng)
        for t in sorted({r["difficulty"] for r in rows})
        if (sub := [r for r in rows if r["difficulty"] == t])}
    return out


def paired_diff(rows_a: list[dict], rows_b: list[dict], metric: str) -> dict:
    """Difference B - A of a pooled ratio over the SAME PRs, with a paired bootstrap.

    Each resample draws one set of PR indices and uses it for both runs, so PR-to-PR
    difficulty (which both conditions share) cancels out instead of widening the interval.
    `p_b_better` is the share of resamples where B - A > 0 (for fabrication_rate, lower is
    better, so read it the other way round). It is a bootstrap proportion, not a p-value."""
    num, den = RATIOS[metric]
    na, da, nb, db = (_sum(rows_a, num), _sum(rows_a, den), _sum(rows_b, num), _sum(rows_b, den))
    if da.sum() == 0 or db.sum() == 0:
        return {"a": None, "b": None, "diff": None, "ci": None, "p_b_better": None}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(na), size=(BOOTSTRAP, len(na)))
    sa, sb = da[idx].sum(1), db[idx].sum(1)
    ok = (sa > 0) & (sb > 0)
    d = nb[idx].sum(1)[ok] / sb[ok] - na[idx].sum(1)[ok] / sa[ok]
    a, b = na.sum() / da.sum(), nb.sum() / db.sum()
    return {"a": round(float(a), 4), "b": round(float(b), 4), "diff": round(float(b - a), 4),
            "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            "p_b_better": round(float((d > 0).mean()), 3)}
