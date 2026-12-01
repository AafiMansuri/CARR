"""Stage 1 "done when" check: for each PR in a split, load the record, get its worktree,
and make one cached LLM call through the client. Run twice: the second run must be $0.

  uv run python scripts/stage1_check.py --split dev --model debug
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

from carr.data.loader import load_records, load_split
from carr.data.repos import checkout
from carr.llm.client import LLMClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="debug")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    records = load_records()
    ids = load_split(args.split)
    client = LLMClient()
    before = client.spent

    def one(task_id: str):
        rec = records[task_id]
        path = checkout(rec)  # instant if already prepared
        msg = [{"role": "user", "content":
                f"In one sentence, what does this PR change?\n\nTitle: {rec.input.title}\n\n"
                f"Diff (truncated for this check):\n{rec.input.diff[:3000]}"}]
        r = client.call(args.model, msg, run_id="stage1-check", max_tokens=120,
                        tags={"task_id": task_id, "node": "stage1_check"})
        return task_id, path, r

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, ids))

    for task_id, path, r in results:
        print(f"{task_id:28s} {'CACHED' if r.cached else 'live  '} {r.provider or '-':14s} "
              f"in={r.input_tokens:5d} out={r.output_tokens:4d} ${r.cost_usd:.5f} | "
              f"{(r.content or '').strip()[:70]!r}")
    live = sum(not r.cached for *_, r in results)
    print(f"\n{len(results)} PRs, {live} live calls, spent this run ${client.spent - before:.5f}, "
          f"total project spend ${client.spent:.4f} of ${client.budget:.0f} cap")


if __name__ == "__main__":
    main()
