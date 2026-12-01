"""Mechanical checks that the judge got the context it should have. Free (no LLM).

  uv run python scripts/judge_context_check.py results/dev_A_deepseek
  uv run python scripts/judge_context_check.py results/dev_A_deepseek --dump agents__3524

For every judged issue and human comment, reports whether the code it points at was
actually shown to the judge, and why not when it wasn't. --dump writes the exact judge
prompt for one PR to results/<run>/judge_prompt_<task>.md so it can be read in full.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from carr.config import load_config
from carr.data.loader import load_records
from carr.data.repos import checkout
from carr.eval.judge import blind_order, hunk_tail, judge_messages
from carr.eval.reference import build_reference, safe_file
from carr.schema import Issue


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--dump", help="task_id whose full judge prompt to write out")
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if load_config(args.run_dir / "config.yaml").split == "test" and not args.allow_test:
        sys.exit("Refusing to inspect a TEST-split run without --allow-test (invariant 2).")

    records = load_records()
    issue_c, human_c, examples = Counter(), Counter(), []
    for row in map(json.loads, open(args.run_dir / "reviews.jsonl")):
        rec = records[row["task_id"]]
        wt = checkout(rec)
        issues = blind_order([Issue(**i) for i in row["consolidated"]])
        comments = list(rec.truth.comments)

        for i in issues:
            f = safe_file(wt, i.file)
            n = len(f.read_text(errors="replace").splitlines()) if f else 0
            if f is None:
                k = "file does not exist"
            elif i.start_line < 1:
                k = "line < 1 (no valid location; diff + evidence windows only)"
            elif i.start_line > n:
                k = "line past end of file"
            else:
                k = "cited line shown"
            issue_c[k] += 1
            if k != "cited line shown" and len(examples) < 6:
                examples.append(f"{row['task_id']} {i.id}: {i.file}:{i.start_line} -> {k}")

        if args.dump == row["task_id"] or any(c.line is None for c in comments):
            ref = build_reference(rec.input, wt, issues, comments)
        for c in comments:
            if not hunk_tail(c.diff_hunk).strip():
                human_c["no hunk text (comment shown without code)"] += 1
            if c.line is not None:
                human_c["line in final version: window shown"] += 1
            elif c.comment_id in ref.relocated:
                human_c["outdated, relocated: window + hunk shown"] += 1
            else:
                human_c["outdated, code gone: hunk only"] += 1

        if args.dump == row["task_id"]:
            msgs = judge_messages(rec, ref, issues, comments)
            out = args.run_dir / f"judge_prompt_{row['task_id']}.md"
            out.write_text(f"# SYSTEM\n\n{msgs[0]['content']}\n\n# USER\n\n{msgs[1]['content']}\n")
            print(f"wrote {out} ({ref.token_count} reference tokens)\n")

    print("Issues (did the judge see the code each one points at?)")
    for k, v in issue_c.most_common():
        print(f"  {v:4d}  {k}")
    for e in examples:
        print(f"        e.g. {e}")
    print("\nHuman comments")
    for k, v in human_c.most_common():
        print(f"  {v:4d}  {k}")


if __name__ == "__main__":
    main()
