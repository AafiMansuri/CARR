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

95% CIs: percentile bootstrap over PRs (resample PRs with replacement, recompute the pooled
ratio). PRs are the unit we sampled, so they are the unit we resample.
"""

from collections import Counter

import numpy as np

BOOTSTRAP = 2000
SEED = 6180


def pr_counts(task_id: str, difficulty: str, comments, issue_status: dict, human_status: dict,
              relocated: dict, evidence: dict) -> dict:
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
