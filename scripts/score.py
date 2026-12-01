"""Score a judged run: one-to-one matching + metrics, before and after critique. Free (no LLM).

  uv run python scripts/score.py results/dev_A_deepseek
  uv run python scripts/score.py results/test_A_deepseek --allow-test

Reads reviews.jsonl + judgments_<judge>.jsonl; writes matches_<judge>.jsonl (per-PR issue and
human statuses, both stages) and metrics_<judge>.json.
"""

import argparse
import json
import sys
from pathlib import Path

from carr.config import load_config
from carr.data.loader import load_records
from carr.eval.matching import match_pr
from carr.eval.metrics import pr_counts, summarise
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
                out[stage] = {"issues": m.issue_status, "humans": m.human_status, "pairs": m.pairs}
                counts[stage].append(pr_counts(t, rec.truth.difficulty, comments, m.issue_status,
                                               m.human_status, j["relocated"], j["evidence"]))
            f.write(json.dumps(out) + "\n")

    metrics = {"run": cfg.name, "judge": args.judge, "judge_version": versions.pop(),
               **{s: summarise(counts[s]) for s in STAGES}}
    (args.run_dir / f"metrics_{args.judge}.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"{cfg.name} | judge {args.judge} {metrics['judge_version']} | {len(judged)} PRs\n")
    keys = ["recall", "recall_reachable", "recall_in_diff", "recall_out_diff", "precision_strict",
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


if __name__ == "__main__":
    main()
