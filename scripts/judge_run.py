"""Judge a finished review run. Paid step (cached); matching/metrics are separate and free.

  uv run python scripts/judge_run.py results/dev_A_deepseek
  uv run python scripts/judge_run.py results/dev_A_deepseek --judge gpt-5-mini-low --limit 2

Reads results/<run>/reviews.jsonl, writes results/<run>/judgments_<judge>.jsonl (one row per
PR) and judge_meta_<judge>.json. Refuses test-split runs without --allow-test (invariant 2).
"""

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from carr.config import load_config
from carr.data.loader import load_records
from carr.data.repos import checkout
from carr.eval.judge import JUDGE_VERSION, judge_pr
from carr.llm.client import LLMClient
from carr.schema import Issue


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--judge", default="gpt-5-mini-low")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--task", action="append", help="only these task_ids (repeatable)")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config(args.run_dir / "config.yaml")
    if cfg.split == "test" and not args.allow_test:
        sys.exit("Refusing to judge a TEST-split run without --allow-test (invariant 2).")

    rows = [json.loads(l) for l in open(args.run_dir / "reviews.jsonl")]
    if args.task:
        rows = [r for r in rows if r["task_id"] in set(args.task)]
    rows = rows[: args.limit]
    records = load_records()
    client = LLMClient(run_log=args.run_dir / f"judge_calls_{args.judge}.jsonl")
    spent0, t0 = client.spent, time.time()

    def one(row: dict) -> dict:
        rec = records[row["task_id"]]
        issues = [Issue(**i) for i in row["consolidated"]]
        return judge_pr(client, args.judge, rec, checkout(rec), issues)

    with ThreadPoolExecutor(args.workers) as pool:
        out = list(pool.map(one, rows))

    path = args.run_dir / f"judgments_{args.judge}.jsonl"
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    labels = Counter(j["label"] for r in out for j in r["judgments"])
    n_err = sum(len(r["errors"]) for r in out)
    agree = [r["sample_agreement"] for r in out if r.get("sample_agreement") is not None]
    meta = {"judge": args.judge, "judge_version": JUDGE_VERSION, "n_prs": len(out),
            "labels": dict(labels), "errors": n_err, "seconds": round(time.time() - t0, 1),
            "mean_sample_agreement": round(sum(agree) / len(agree), 3) if agree else None,
            "spent_this_run_usd": round(client.spent - spent0, 5),
            "project_spend_usd": round(client.spent, 4)}
    (args.run_dir / f"judge_meta_{args.judge}.json").write_text(json.dumps(meta, indent=2) + "\n")
    for r in out:
        c = Counter(j["label"] for j in r["judgments"])
        print(f"  {r['task_id']:28s} ref={r['reference_tokens']:6d}tok issues={r['n_issues']:2d} "
              f"humans={r['n_humans']:2d} {dict(c)} errors={len(r['errors'])}")
    print(f"\n{dict(labels)} | errors {n_err} | sample agreement {meta['mean_sample_agreement']} "
          f"| ${meta['spent_this_run_usd']:.4f} "
          f"(project ${meta['project_spend_usd']:.4f}) | {meta['seconds']}s -> {path}")


if __name__ == "__main__":
    main()
