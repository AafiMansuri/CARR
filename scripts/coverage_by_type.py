"""Did the context bundle contain the code the human commented on? By difficulty type. Free.

  uv run python scripts/coverage_by_type.py --allow-test

For each reachable human comment (its code still exists in the reviewed version), per setup:
  covered   the bundle has a snippet of that file spanning the commented line
  file      the bundle has some snippet of that file
  caught    the judge (v7) matched the comment to a final issue
  caught & covered
Also, for C: snippets per PR, snippets from files the PR does not change, and bundle tokens
used. Setup O (oracle, dev only) is built from the comments, so its coverage is ~100% by
construction; it shows what recall looks like when the right code is in hand.

Caveat: "covered" means the exact commented line. A comment about code elsewhere ("this
breaks the caller in X") is not detected. Diff lines are in every setup's prompt anyway.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from carr.data.loader import load_records
from carr.eval.metrics import comment_line

JUDGE = "judge-v7"
SETUPS = {"dev": ["A", "B", "C", "O"], "test": ["A", "B", "C"]}


def load(run: str, name: str) -> dict:
    return {r["task_id"]: r for r in map(json.loads, open(Path("results") / run / name))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if not args.allow_test:
        sys.exit("Reads TEST outputs too: pass --allow-test (invariant 2; analysis only, nothing tuned).")
    R = load_records()
    for split, setups in SETUPS.items():
        runs = {s: (load(f"{split}_{s}_deepseek", "reviews.jsonl"),
                    load(f"{split}_{s}_deepseek", f"matches_{JUDGE}.jsonl")) for s in setups}
        jud = load(f"{split}_A_deepseek", f"judgments_{JUDGE}.jsonl")   # relocation is setup-free
        tab = defaultdict(lambda: defaultdict(int))
        for t in runs["A"][0]:
            k = tab[R[t].truth.difficulty]
            for h in R[t].truth.comments:
                line = comment_line(h, jud[t]["relocated"])
                if line is None:
                    continue
                k["reachable"] += 1
                k["on diff line"] += bool(h.is_in_diff)
                for s, (rev, mat) in runs.items():
                    caught = mat[t]["consolidated"]["humans"][h.comment_id] == "CAUGHT"
                    k[f"{s} caught"] += caught
                    if s == "A":
                        continue
                    snips = rev[t]["bundle"]["snippets"]
                    cov = any(x["path"] == h.file and x["start_line"] <= line <= x["end_line"] for x in snips)
                    k[f"{s} covered"] += cov
                    k[f"{s} file"] += any(x["path"] == h.file for x in snips)
                    k[f"{s} caught&covered"] += caught and cov
        print(f"\n=== {split} (reachable comments)")
        for ty in sorted(tab):
            print(f"  {ty}: " + ", ".join(f"{c} {v}" for c, v in tab[ty].items()))
        rev = runs["C"][0]
        for ty in sorted(tab):
            ts = [t for t in rev if R[t].truth.difficulty == ty]
            snips = [rev[t]["bundle"]["snippets"] for t in ts]
            other = sum(x["path"] not in R[t].input.changed_files for t, s in zip(ts, snips) for x in s)
            used = sum(rev[t]["bundle"]["build_stats"].get("used", 0) for t in ts)
            print(f"  C {ty}: {len(ts)} PRs, {sum(map(len, snips)) / len(ts):.1f} snippets/PR, "
                  f"{other / len(ts):.1f} from unchanged files, {used / len(ts):.0f} tokens used")


if __name__ == "__main__":
    main()
