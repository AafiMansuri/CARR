"""Paired comparison of two scored runs on the same PRs (e.g. condition A vs B). Free.

  uv run python scripts/compare.py results/dev_A_deepseek results/dev_B_deepseek
  uv run python scripts/compare.py RUN_A RUN_B --stage final

Reads per_pr_<judge>.jsonl from both runs (written by score.py). Only PRs present in both
are compared; any dropped PR is listed. Refuses test-split runs without --allow-test.
"""

import argparse
import json
import sys
from pathlib import Path

from carr.config import load_config
from carr.eval.metrics import paired_diff

METRICS = ["recall", "recall_reachable", "proxy_recall_5", "recall_in_diff", "recall_out_diff",
           "precision_strict", "precision_lenient", "fabrication_rate", "evidence_found"]


def load(run: Path, judge: str, stage: str) -> dict[str, dict]:
    rows = [json.loads(l) for l in open(run / f"per_pr_{judge}.jsonl")]
    return {r["task_id"]: r for r in rows if r["stage"] == stage}


def mean_bundle_tokens(run: Path, ids: list[str]) -> float:
    rev = {r["task_id"]: r for r in map(json.loads, open(run / "reviews.jsonl"))}
    return sum(rev[t]["bundle"]["token_count"] for t in ids) / len(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--judge", default="gpt-5-mini-low")
    ap.add_argument("--stage", default="consolidated", choices=["consolidated", "final"])
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()

    for run in (args.run_a, args.run_b):
        if load_config(run / "config.yaml").split == "test" and not args.allow_test:
            sys.exit("Refusing to compare TEST-split runs without --allow-test (invariant 2).")

    a, b = load(args.run_a, args.judge, args.stage), load(args.run_b, args.judge, args.stage)
    versions = {r["judge_version"] for r in [*a.values(), *b.values()]}
    if len(versions) != 1:
        sys.exit(f"Runs were judged with different judge versions {versions}; re-judge first.")
    ids = sorted(set(a) & set(b))
    dropped = sorted(set(a) ^ set(b))
    ra, rb = [a[t] for t in ids], [b[t] for t in ids]

    out = {"a": str(args.run_a), "b": str(args.run_b), "stage": args.stage, "n_prs": len(ids),
           "dropped": dropped, "judge_version": versions.pop(),
           "bundle_tokens_mean": {"a": round(mean_bundle_tokens(args.run_a, ids)),
                                  "b": round(mean_bundle_tokens(args.run_b, ids))},
           "metrics": {m: paired_diff(ra, rb, m) for m in METRICS}}
    types = sorted({r["difficulty"] for r in ra})
    out["recall_by_type"] = {t: paired_diff([r for r in ra if r["difficulty"] == t],
                                            [r for r in rb if r["difficulty"] == t], "recall")
                             for t in types}
    name = f"compare_{args.run_a.name}__{args.run_b.name}_{args.stage}.json"
    (args.run_b / name).write_text(json.dumps(out, indent=2) + "\n")

    print(f"{args.run_a.name} (A) vs {args.run_b.name} (B) | {args.stage} | {len(ids)} paired PRs"
          + (f" | dropped {dropped}" if dropped else ""))
    print(f"bundle tokens mean: A {out['bundle_tokens_mean']['a']}, B {out['bundle_tokens_mean']['b']}\n")
    print(f"{'metric':20s} {'A':>7s} {'B':>7s} {'B-A':>8s}  {'95% CI':>18s}  P(B>A)")
    rows = [(m, v) for m, v in out["metrics"].items()] + \
           [(f"recall {t.split('_')[0]}", v) for t, v in out["recall_by_type"].items()]
    for m, v in rows:
        if v["diff"] is None:
            print(f"{m:20s}    n/a")
            continue
        print(f"{m:20s} {v['a']:7.3f} {v['b']:7.3f} {v['diff']:+8.3f}  "
              f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  {v['p_b_better']:.2f}")
    print("\nfabrication_rate: lower is better, so P(B>A) near 0 favours B.")


if __name__ == "__main__":
    main()
