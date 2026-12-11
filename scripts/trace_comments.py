"""Follow each human comment of one PR through the pipeline. Free (reads stored outputs).

  uv run python scripts/trace_comments.py results/dev_A_deepseek falcon__2446
  uv run python scripts/trace_comments.py results/dev_C_deepseek falcon__2446 --k 10

For every human comment: where it is (or that its code is gone), then, stage by stage, the
AI issues within k lines of it: drafted by which specialist, kept or merged by the
consolidator, kept or dropped by the critique (with its reason), shortlisted by the judge,
and the verifier's verdict with what each side asks for. The last line says where the
comment was lost: no nearby issue / dropped by merge / dropped by critique / not
shortlisted / rejected by verifier (different concern) / CAUGHT.
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

from carr.data.loader import load_records
from carr.eval.metrics import comment_line

JUDGE = "judge-v7"


def near(issue: dict, file: str, line: int, k: int) -> int | None:
    if issue["file"] != file:
        return None
    lo, hi = issue["start_line"], issue["end_line"] or issue["start_line"]
    d = 0 if lo <= line <= hi else min(abs(line - lo), abs(line - hi))
    return d if d <= k else None


def short(text: str, n: int = 150) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("task_id")
    ap.add_argument("--k", type=int, default=10, help="lines either side that count as 'nearby'")
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if "split: test" in (args.run_dir / "config.yaml").read_text() and not args.allow_test:
        sys.exit("TEST run: pass --allow-test (invariant 2).")

    find = lambda f: next(r for r in map(json.loads, open(args.run_dir / f)) if r["task_id"] == args.task_id)
    rev, jud, mat = find("reviews.jsonl"), find(f"judgments_{JUDGE}.jsonl"), find(f"matches_{JUDGE}.jsonl")
    rec = load_records()[args.task_id]
    cons_ids = {i["id"] for i in rev["consolidated"]}
    final_ids = {i["id"] for i in rev["final"]}
    verdict = {v["id"]: v for v in rev["verdicts"]}
    jmap = {j["issue_id"]: j for j in jud["judgments"]}
    merged_into = {}                     # draft id -> consolidated id that absorbed it (by text identity)
    for c in rev["consolidated"]:
        merged_into[c["id"]] = c["id"]

    print(f"# {args.task_id} ({rev['condition']}): {rec.input.title}")
    print(f"  {len(rev['drafts'])} drafts -> {len(rev['consolidated'])} merged -> {len(rev['final'])} after critique\n")
    for h in rec.truth.comments:
        status = mat["consolidated"]["humans"][h.comment_id]
        line = comment_line(h, jud["relocated"])
        print(f"## {h.comment_id} [{status}] {h.file}:{line if line is not None else 'code gone'}")
        print(textwrap.indent(textwrap.fill(short(h.body, 400), 100), "   > "))
        by = [iid for iid, cid in mat["consolidated"]["pairs"] if cid == h.comment_id]
        if status == "CAUGHT":
            i = next(x for x in rev["consolidated"] if x["id"] == by[0])
            where = f"{i['file']}:{i['start_line']}"
            print(f"   CAUGHT by {by[0]} at {where}: {short(i['description'])}\n")
            continue
        if line is None:
            print("   lost: the commented code no longer exists in the reviewed version\n")
            continue
        drafts = [(near(i, h.file, line, args.k), i) for i in rev["drafts"]]
        drafts = sorted([(d, i) for d, i in drafts if d is not None], key=lambda x: x[0])
        if not drafts:
            print(f"   no AI issue within {args.k} lines")
            print("   lost: no nearby issue\n")
            continue
        stages = []
        for d, i in drafts:
            iid = i["id"]
            if iid not in cons_ids:
                where = "merged away (another issue kept)"
                stages.append("merge")
            elif iid not in final_ids:
                where = f"DROPPED by critique: {short(verdict.get(iid, {}).get('reason', ''), 120)}"
                stages.append("critique")
            else:
                j = jmap.get(iid, {})
                v = next((v for v in j.get("verifications", []) if v["comment_id"] == h.comment_id), None)
                if h.comment_id in j.get("matches", []):
                    where = "kept -> shortlisted -> CONFIRMED same change"
                    stages.append("caught")
                elif v is not None:
                    where = "kept -> shortlisted -> verifier: DIFFERENT change"
                    stages.append("verifier")
                else:
                    where = "kept -> not shortlisted by the judge"
                    stages.append("shortlist")
            print(f"   - {iid} ({d} lines away): {short(i['description'])}")
            print(f"       {where}")
            if stages[-1] in ("verifier", "caught") and v:
                print(f"       human asks: {short(v['human_asks'], 140)}")
                print(f"       issue asks: {short(v['issue_asks'], 140)}")
        order = ["caught", "verifier", "shortlist", "critique", "merge"]
        best = min(stages, key=order.index)
        label = {"caught": "CAUGHT", "verifier": "lost: nearby issue raised a different concern",
                 "shortlist": "lost: nearby issue never shortlisted as a possible match",
                 "critique": "lost: the only nearby issue(s) were dropped by critique",
                 "merge": "lost: the only nearby issue(s) were merged away"}[best]
        print(f"   {label}\n")


if __name__ == "__main__":
    main()
