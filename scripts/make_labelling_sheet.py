"""Build the blind labelling sheet for judge validation (DEV runs only). Free (no LLM).

  uv run python scripts/make_labelling_sheet.py

Two kinds of items, sampled with a fixed seed from the judged dev runs of A, B and C:
  issue    one pipeline issue + all human comments on that PR. You label it CONFIRMED /
           PLAUSIBLE / FABRICATED and, if CONFIRMED, which comment(s) it matches.
           Stratified by the JUDGE's label: ISSUES_PER_CELL per (label, condition).
  comment  a reachable human comment the judge marked MISSED although some issue sits
           within 5 lines of it (judge and location proxy disagree). You say which, if any,
           of the nearby issues raises the same concern. Estimates how often the judge
           misses real matches.

Blind: the sheet never shows the condition, the judge's label or its matches. Those are in
key.jsonl, which you should not open until labels.csv is filled in. Items are interleaved
across strata, so the first SANITY_BATCH items are already a balanced pre-M2 sanity check.
The 2 PRs used to tune the judge (v2) are excluded.

Writes results/labelling/{sheet.md, labels.csv, key.jsonl}. Refuses to overwrite a
labels.csv that already has answers.
"""

import csv
import json
import random
import sys
from pathlib import Path

from carr.data.loader import load_records
from carr.data.repos import checkout
from carr.eval.judge import hunk_scope, hunk_tail
from carr.eval.metrics import comment_line
from carr.eval.reference import safe_file
from carr.context.static_expansion import shown_lines
from carr.schema import Issue

RUNS = {"A": "dev_A_deepseek", "B": "dev_B_deepseek", "C": "dev_C_deepseek"}
JUDGE = "gpt-5-mini-low"
OUT = Path("results/labelling")
SEED = 6180                  # which items are sampled
ORDER_SEED = 61802           # their order (re-drawn Dec 2: an earlier order was printed in a log)
ISSUES_PER_CELL = 4          # x 3 labels x 3 conditions = 36 issue items
COMMENTS_PER_CONDITION = 4   # x 3 conditions = 12 comment items
SANITY_BATCH = 16
TUNING_PRS = {"agents__3524", "chia-blockchain__20282"}
CODE_WINDOW = 12             # lines of code shown around an issue
HUNK_LINES = 12              # lines of a human comment's hunk shown
PROXY_K = 5


def load_run(name: str):
    d = Path("results") / name
    reviews = {r["task_id"]: r for r in map(json.loads, open(d / "reviews.jsonl"))}
    judged = {r["task_id"]: r for r in map(json.loads, open(d / f"judgments_{JUDGE}.jsonl"))}
    matches = {r["task_id"]: r for r in map(json.loads, open(d / f"matches_{JUDGE}.jsonl"))}
    cfg = (d / "config.yaml").read_text()
    if "split: dev" not in cfg:
        sys.exit(f"{name} is not a dev run; the labelling sheet uses dev only (invariant 2).")
    return reviews, judged, matches


def code_window(wt: Path, diff: str, path: str, start: int, end: int) -> str:
    p = safe_file(wt, path)
    if p is None:
        return f"(file {path} does not exist after the PR)"
    lines = p.read_text(errors="replace").splitlines()
    lo, hi = max(1, start - CODE_WINDOW), min(len(lines), end + CODE_WINDOW)
    shown = shown_lines(diff).get(path, set())
    w = len(str(hi))
    body = "\n".join(f"{'>' if start <= k <= end else ' '}{k:>{w}}{'+' if k in shown else ' '}| "
                     f"{lines[k - 1]}" for k in range(lo, hi + 1))
    return (f"`{path}` lines {lo}-{hi} of {len(lines)} (after the PR; `>` = cited lines, "
            f"`+` = lines the diff shows)\n```\n{body}\n```")


def render_comment(hid: str, c, relocated: dict) -> str:
    line = comment_line(c, relocated)
    where = f"line {line}" if line is not None else "outdated (code changed after the comment)"
    scope = hunk_scope(c.diff_hunk)
    hunk = hunk_tail(c.diff_hunk, HUNK_LINES).strip("\n")
    code = ["```diff", hunk, "```"] if hunk.strip() else ["(no diff hunk recorded for this comment)"]
    return "\n".join([f"**{hid}** `{c.file}` ({where})" + (f" in `{scope}`" if scope else ""),
                      *code,
                      "> " + c.body.strip().replace("\n", "\n> ")])


def render_issue(iid: str, i: Issue) -> str:
    lines = f"{i.start_line}" if i.end_line is None else f"{i.start_line}-{i.end_line}"
    return "\n".join([f"**{iid}** `{i.file}` line {lines}", "", i.description.strip(), "",
                      "Evidence quoted by the reviewer:", "```", i.evidence.rstrip(), "```"])


def main() -> None:
    lab = OUT / "labels.csv"
    if lab.exists() and any(r.get("your_label") or r.get("your_matches")
                            for r in csv.DictReader(open(lab))):
        sys.exit(f"{lab} already has answers; move it away before regenerating.")
    OUT.mkdir(parents=True, exist_ok=True)
    records = load_records()
    rng = random.Random(SEED)
    strata: dict[tuple, list[dict]] = {}

    for cond, name in RUNS.items():
        reviews, judged, matches = load_run(name)
        issue_pool = {l: [] for l in ("CONFIRMED", "PLAUSIBLE", "FABRICATED")}
        comment_pool = []
        for t, j in judged.items():
            if t in TUNING_PRS:
                continue
            for x in j["judgments"]:
                if x["label"] in issue_pool:
                    issue_pool[x["label"]].append({"kind": "issue", "condition": cond, "task_id": t,
                                                   "issue_id": x["issue_id"], "judge_label": x["label"],
                                                   "judge_matches": x["matches"]})
            m = matches[t]["consolidated"]
            for cid in m["proxy5_hits"]:
                if m["humans"][cid] == "MISSED":
                    comment_pool.append({"kind": "comment", "condition": cond, "task_id": t,
                                         "comment_id": cid})
        for label, pool in issue_pool.items():
            strata[("issue", label, cond)] = rng.sample(pool, min(ISSUES_PER_CELL, len(pool)))
        strata[("comment", cond)] = rng.sample(comment_pool, min(COMMENTS_PER_CONDITION, len(comment_pool)))

    # interleave: one item from each stratum in turn, so any prefix is balanced
    order = sorted(strata)
    random.Random(ORDER_SEED).shuffle(order)
    items = []
    while any(strata[k] for k in order):
        for k in order:
            if strata[k]:
                items.append(strata[k].pop(0))

    runs = {c: load_run(n) for c, n in RUNS.items()}
    parts = ["# Judge validation: labelling sheet", "",
             "For each item, fill in its row in `labels.csv`. Don't open `key.jsonl` until "
             "you're done.", "",
             "- **issue** items: label the automated issue `C` (CONFIRMED: a human comment "
             "raises the same concern and would lead to the same kind of change), `P` "
             "(PLAUSIBLE: no human raises it, but its claims about the code are correct), or "
             "`F` (FABRICATED: a factually wrong claim about the code, or code that does not "
             "exist). For `C`, put the matching comment ids in `your_matches` (e.g. `H2;H5`).",
             "- **comment** items: put the ids of the listed issues that raise the same "
             "concern as the human comment in `your_matches`, or `none`. Leave `your_label` "
             "empty.",
             f"- The first {SANITY_BATCH} items are the pre-M2 sanity batch.",
             "- Comments are on the PR as it was when the reviewer wrote them; the code shown is "
             "the final PR, so a concern may already be fixed there. Judge the issue against the "
             "comment's concern anyway, and note such cases in `notes`.", ""]
    key = []
    for n, it in enumerate(items, 1):
        cond, t = it["condition"], it["task_id"]
        reviews, judged, _ = runs[cond]
        rec, rev = records[t], reviews[t]
        relocated = judged[t]["relocated"]
        wt = checkout(rec)
        comments = list(rec.truth.comments)
        hids = {c.comment_id: f"H{k}" for k, c in enumerate(comments, 1)}
        head = [f"---", f"## Item {n:02d} ({it['kind']})",
                f"**PR:** {rec.input.repo}: {rec.input.title}  ",
                f"**Changed files:** {', '.join(f'`{f}`' for f in rec.input.changed_files[:12])}"
                + (" ..." if len(rec.input.changed_files) > 12 else ""), ""]
        if it["kind"] == "issue":
            i = next(Issue(**x) for x in rev["consolidated"] if x["id"] == it["issue_id"])
            body = ["### Automated issue", render_issue("I", i), "",
                    "### Code at the issue", code_window(wt, rec.input.diff, i.file, i.start_line,
                                                         i.end_line or i.start_line), "",
                    "### Human comments on this PR",
                    *[render_comment(hids[c.comment_id], c, relocated) + "\n" for c in comments]]
            key.append({**it, "item": n, "judge_matches": [hids[c] for c in it["judge_matches"]]})
        else:
            c = next(c for c in comments if c.comment_id == it["comment_id"])
            line = comment_line(c, relocated)
            near = [Issue(**x) for x in rev["consolidated"]
                    if x["file"] == c.file and min(abs(line - x["start_line"]),
                                                    abs(line - (x["end_line"] or x["start_line"]))) <= 20
                    or (x["file"] == c.file and x["start_line"] <= line <= (x["end_line"] or 0))]
            near = sorted(near, key=lambda i: i.start_line)
            iids = {i.id: f"I{k}" for k, i in enumerate(near, 1)}
            body = ["### Human comment", render_comment("H", c, relocated), "",
                    "### Code at the comment", code_window(wt, rec.input.diff, c.file, line, line), "",
                    "### Automated issues near it (same file, within 20 lines)",
                    *[render_issue(iids[i.id], i) + "\n" for i in near]]
            key.append({**it, "item": n, "nearby": iids})
        parts += head + body
    (OUT / "sheet.md").write_text("\n".join(parts) + "\n")
    with open(lab, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "kind", "your_label", "your_matches", "notes"])
        for k in key:
            w.writerow([k["item"], k["kind"], "", "", ""])
    with open(OUT / "key.jsonl", "w") as f:
        f.writelines(json.dumps(k) + "\n" for k in key)
    kinds = {}
    for k in key:
        s = k["kind"] if k["kind"] == "comment" else k["judge_label"]
        kinds[s] = kinds.get(s, 0) + 1
    print(f"{len(key)} items {kinds} -> {OUT}/sheet.md (+ labels.csv, key.jsonl)")


if __name__ == "__main__":
    main()
