"""Run the review pipeline for one config over its split.

  uv run python scripts/run_experiment.py configs/smoke_A_debug.yaml
  uv run python scripts/run_experiment.py configs/test_A_deepseek.yaml --allow-test

Writes results/<name>/:
  config.yaml      exact config used
  meta.json        git commit (+ dirty flag), timings, spend, error counts
  reviews.jsonl    one line per PR: bundle stats, drafts, consolidated, final, verdicts, errors
  llm_calls.jsonl  every LLM call of this run (cached or live) with tokens, cost, provider
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from carr.config import load_config
from carr.tracing import graph_config
from carr.data.loader import load_records, load_split
from carr.data.repos import checkout, read_marker
from carr.llm.client import LLMClient
from carr.review.graph import RunContext, build_graph


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "src", "scripts", "configs"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--allow-test", action="store_true",
                    help="required to run on the held-out test split (invariant 2)")
    ap.add_argument("--limit", type=int, help="only the first N PRs (debugging)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if cfg.split == "test" and not args.allow_test:
        sys.exit("Refusing to run on the TEST split without --allow-test (invariant 2).")
    if cfg.condition == "O" and cfg.split == "test":
        sys.exit("The oracle diagnostic reads the answer key; it never runs on the test split.")

    out = Path("results") / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")
    for f in ("reviews.jsonl", "llm_calls.jsonl"):
        (out / f).unlink(missing_ok=True)

    records = load_records()
    ids = load_split(cfg.split)[: args.limit]
    client = LLMClient(run_log=out / "llm_calls.jsonl")
    graph = build_graph(cfg.condition)
    oracle = None
    if cfg.condition == "O":   # built here from ground truth; the graph only receives bundles
        from carr.context.oracle import build_oracle
        oracle = {t: build_oracle(records[t], checkout(records[t])) for t in ids}
    ctx = RunContext(client=client, model=cfg.model, run_id=cfg.run_id, max_issues=cfg.max_issues,
                     agent_max_turns=cfg.agent_max_turns, oracle_bundles=oracle)
    spent_before, t0 = client.spent, time.time()

    def review(task_id: str) -> dict:
        rec = records[task_id]
        state = graph.invoke({"pr": rec.input, "repo_path": str(checkout(rec))},
                             graph_config(task_id, cfg.condition, split=cfg.split, run_id=cfg.run_id),
                             context=ctx)
        b = state["bundle"]
        wt = read_marker(task_id)  # checkout() verified it; record exactly which code was seen
        return {
            "task_id": task_id, "condition": cfg.condition, "model": cfg.model,
            "worktree": {"fingerprint": wt["fingerprint"], "method": wt["method"]},
            "bundle": {"token_count": b.token_count, "n_snippets": len(b.snippets),
                       "retrieval": b.retrieval.model_dump(), "build_stats": b.build_stats,
                       "snippets": [{"path": x.path, "start_line": x.start_line,
                                     "end_line": x.end_line, "source": x.source,
                                     "reason": x.reason} for x in b.snippets]},
            "drafts": [i.model_dump() for i in state.get("drafts", [])],
            "consolidated": [i.model_dump() for i in state.get("consolidated", [])],
            "final": [i.model_dump() for i in state.get("final", [])],
            "verdicts": state.get("verdicts", []),
            "errors": state.get("errors", []),
        }

    rows, failed = [], []
    with ThreadPoolExecutor(cfg.workers) as pool:
        futs = {pool.submit(review, t): t for t in ids}
        for f in as_completed(futs):
            t = futs[f]
            try:
                row = f.result()
            except Exception as e:  # BudgetExceeded and unexpected errors stop nothing else
                failed.append({"task_id": t, "error": f"{type(e).__name__}: {e}"})
                print(f"  FAILED {t}: {type(e).__name__}: {str(e)[:150]}")
                continue
            rows.append(row)
            print(f"  {t:28s} drafts={len(row['drafts']):2d} consolidated={len(row['consolidated']):2d} "
                  f"final={len(row['final']):2d} errors={len(row['errors'])}")

    rows.sort(key=lambda r: r["task_id"])
    with open(out / "reviews.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {**git_state(), "config": cfg.model_dump(), "n_prs": len(ids), "n_ok": len(rows),
            "failed": failed, "seconds": round(time.time() - t0, 1),
            "spent_this_run_usd": round(client.spent - spent_before, 5),
            "project_spend_usd": round(client.spent, 4),
            "node_errors": sum(len(r["errors"]) for r in rows)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    n = max(len(rows), 1)
    print(f"\n{len(rows)}/{len(ids)} PRs | mean drafts {sum(len(r['drafts']) for r in rows)/n:.1f} "
          f"-> consolidated {sum(len(r['consolidated']) for r in rows)/n:.1f} "
          f"-> final {sum(len(r['final']) for r in rows)/n:.1f} | node errors {meta['node_errors']} "
          f"| ${meta['spent_this_run_usd']:.4f} this run, ${meta['project_spend_usd']:.4f} total "
          f"| {meta['seconds']}s | git dirty={meta['dirty']}")


if __name__ == "__main__":
    main()
