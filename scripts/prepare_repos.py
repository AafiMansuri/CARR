"""Clone repositories and build per-PR worktrees for a split. Safe to re-run.

  uv run python scripts/prepare_repos.py --split smoke
  uv run python scripts/prepare_repos.py --split dev --split test
  uv run python scripts/prepare_repos.py --data-only      # dataset only (re-scoring)

On a fresh machine, make_splits.py is NOT needed (splits are committed);
this script downloads the pinned dataset if missing, then prepares repos/ and worktrees/.
Repos are processed in parallel; PRs within one repo sequentially (one clone, many worktrees).
"""

import argparse
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from carr.data.loader import RAW_DIR, download, load_records, load_split
from carr.data.repos import RepoError, checkout


def _prepare_repo(records):
    done, failed = [], []
    for rec in records:
        try:
            checkout(rec)
            done.append(rec.input.task_id)
        except RepoError as e:
            failed.append((rec.input.task_id, str(e)))
    return done, failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="append", choices=["smoke", "dev", "test"])
    ap.add_argument("--data-only", action="store_true",
                    help="only download the pinned dataset (enough to re-score committed runs)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if not (RAW_DIR / "dataset" / "prs.jsonl").exists():
        download()
    if args.data_only:
        print(f"dataset ready in {RAW_DIR}")
        return
    if not args.split:
        ap.error("--split is required unless --data-only")
    records = load_records()
    ids = sorted({t for s in args.split for t in load_split(s)})

    by_repo = defaultdict(list)
    for t in ids:
        by_repo[records[t].input.repo].append(records[t])

    start = time.time()
    done, failed = [], []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_prepare_repo, recs): repo for repo, recs in by_repo.items()}
        for f in as_completed(futures):
            d, fl = f.result()
            done += d
            failed += fl
            print(f"  {futures[f]}: {len(d)} ok, {len(fl)} failed")

    print(f"\n{len(done)}/{len(ids)} PRs ready across {len(by_repo)} repos in {time.time() - start:.0f}s")
    for t, err in failed:
        print(f"FAILED {t}: {err}")


if __name__ == "__main__":
    main()
