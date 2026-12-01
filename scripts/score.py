"""Score a judged run: one-to-one matching + metrics, before and after critique. Free (no LLM).

  uv run python scripts/score.py results/dev_A_deepseek
  uv run python scripts/score.py results/test_A_deepseek --allow-test

Reads reviews.jsonl + judgments_<judge>.jsonl; writes matches_<judge>.jsonl (per-PR issue and
human statuses, both stages), metrics_<judge>.json, and per_pr_<judge>.jsonl (per-PR counts,
the input to compare.py).
"""

import argparse
import json
import sys
from pathlib import Path

from scipy.stats import spearmanr

from carr.config import load_config
from carr.data.loader import load_records
from carr.eval.matching import match_pr
from carr.eval.metrics import comment_line, location_hits, pr_counts, summarise
from carr.schema import Issue

STAGES = ("consolidated", "final")


def fmt(m: dict) -> str:
    if m["value"] is None:
        return "   n/a"
    lo, hi = m["ci"]
    return f"{m['value']:.3f} [{lo:.3f}-{hi:.3f}] (n={m['n']})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--judge", default="gpt-5-mini-low")
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.run_dir / "config.yaml")
    if cfg.split == "test" and not args.allow_test:
        sys.exit("Refusing to score a TEST-split run without --allow-test (invariant 2).")

    records = load_records()
    reviews = {r["task_id"]: r for r in map(json.loads, open(args.run_dir / "reviews.jsonl"))}
    judged = [json.loads(l) for l in open(args.run_dir / f"judgments_{args.judge}.jsonl")]
    versions = {j["judge_version"] for j in judged}
    if len(versions) != 1:
        sys.exit(f"Mixed judge versions in one file: {versions}; re-run judge_run.py.")

    counts = {s: [] for s in STAGES}
    # judge vs location proxy, per reachable comment (consolidated stage): the disagreements
    # are the most informative items for judge validation.
    agree = {"both": 0, "judge_only": 0, "proxy_only": 0, "neither": 0}
    with open(args.run_dir / f"matches_{args.judge}.jsonl", "w") as f:
        for j in judged:
            t = j["task_id"]
            rec, rev = records[t], reviews[t]
            issues = [Issue(**i) for i in rev["consolidated"]]
            js = {x["issue_id"]: x for x in j["judgments"]}
            comments = list(rec.truth.comments)
            out = {"task_id": t}
            for stage in STAGES:
                subset = None if stage == "consolidated" else {i["id"] for i in rev["final"]}
                m = match_pr(issues, comments, js, j["relocated"], subset)
                pool = [i for i in issues if subset is None or i.id in subset]
                proxy = location_hits(pool, comments, j["relocated"], 5)
                out[stage] = {"issues": m.issue_status, "humans": m.human_status, "pairs": m.pairs,
                              "proxy5_hits": sorted(proxy)}
                counts[stage].append(pr_counts(t, rec.truth.difficulty, comments, m.issue_status,
                                               m.human_status, j["relocated"], j["evidence"], pool))
                if stage == "consolidated":
                    for c in comments:
                        if comment_line(c, j["relocated"]) is None:
                            continue
                        jh, ph = m.human_status[c.comment_id] == "CAUGHT", c.comment_id in proxy
                        agree["both" if jh and ph else "judge_only" if jh else
                              "proxy_only" if ph else "neither"] += 1
            f.write(json.dumps(out) + "\n")

    rows = [r for r in counts["consolidated"] if r.get("h_reachable")]
    jr = [r["caught_reachable"] / r["h_reachable"] for r in rows]
    pr = [r["proxy5_hit"] / r["h_reachable"] for r in rows]
    rho = spearmanr(jr, pr) if len(rows) > 2 and len(set(jr)) > 1 and len(set(pr)) > 1 else None
    metrics = {"run": cfg.name, "judge": args.judge, "judge_version": versions.pop(),
               **{s: summarise(counts[s]) for s in STAGES},
               "judge_vs_proxy5": {"reachable_comments": agree,
                                   "per_pr_spearman": None if rho is None else
                                   {"rho": round(float(rho.statistic), 3), "p": round(float(rho.pvalue), 4),
                                    "n_prs": len(rows)}}}
    (args.run_dir / f"metrics_{args.judge}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with open(args.run_dir / f"per_pr_{args.judge}.jsonl", "w") as f:  # input to compare.py
        for stage in STAGES:
            for r in counts[stage]:
                f.write(json.dumps({"stage": stage, "judge_version": metrics["judge_version"], **r}) + "\n")

    print(f"{cfg.name} | judge {args.judge} {metrics['judge_version']} | {len(judged)} PRs\n")
    keys = ["recall", "recall_reachable", "proxy_recall_5", "proxy_recall_10", "proxy_recall_20",
            "recall_in_diff", "recall_out_diff", "precision_strict",
            "precision_lenient", "fabrication_rate", "duplicate_rate", "evidence_found"]
    for stage in STAGES:
        m = metrics[stage]
        print(f"[{stage}]  issues/PR {m['issues_per_pr']}  unjudged {m['unjudged']}  "
              f"per-PR mean recall {m['recall_per_pr_mean']}")
        for k in keys:
            print(f"  {k:18s} {fmt(m[k])}")
        for t, v in m["recall_by_type"].items():
            print(f"  recall {t:22s} {fmt(v)}")
        print()
    jp = metrics["judge_vs_proxy5"]
    print(f"judge vs proxy(5), reachable comments: {jp['reachable_comments']} | "
          f"per-PR Spearman {jp['per_pr_spearman']}")


if __name__ == "__main__":
    main()
