"""Build the HELD-OUT validation sample for judge v7 (dev runs only). Free.

  uv run python scripts/make_heldout.py

Drawn after judge v7 was locked, from the v7 judgments of dev A, B and C v2, excluding every
issue and pair used to tune v7 (results/labelling/key.jsonl, pairs_key.jsonl) and the two
PRs used to tune judge v2. These are the figures we report for the judge.

  issues  ISSUES_PER_CELL per (v7 label x condition). The annotator labels correctness
          (P / F); compared with v7's claim check (stored for CONFIRMED issues too).
  pairs   v7 verified matches and v7 verifier rejections, PAIRS_PER_CONDITION each. The
          annotator answers Y / N / U (same change?); compared with the verifier.

Annotator files (no judge information): results/heldout/{issues.md, pairs.md}.
Key: results/heldout/key.jsonl. Scored by scripts/heldout_agreement.py.
"""

import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_labelling_sheet import code_window, render_issue  # noqa: E402
from make_pair_sheet import GUIDE as PAIR_GUIDE  # noqa: E402

from carr.data.loader import load_records  # noqa: E402
from carr.data.repos import checkout  # noqa: E402
from carr.eval.judge import hunk_scope, hunk_tail  # noqa: E402
from carr.eval.metrics import comment_line  # noqa: E402
from carr.schema import Issue  # noqa: E402

RUNS = {"A": "dev_A_deepseek", "B": "dev_B_deepseek", "C": "dev_C_deepseek"}
JUDGE = "judge-v7"
OUT = Path("results/heldout")
SEED, ORDER_SEED = 61807, 61808
ISSUES_PER_CELL = 4                 # x 3 labels x 3 conditions = 36
PAIRS_PER_CONDITION = {"v7_match": 4, "v7_rejected": 3}   # x 3 conditions = 21
TUNING_PRS = {"agents__3524", "chia-blockchain__20282"}
LAB = Path("results/labelling")



def main() -> None:
    if (OUT / "key.jsonl").exists():
        sys.exit(f"{OUT}/key.jsonl exists: the held-out sample is drawn once. Move it away to redraw.")
    OUT.mkdir(parents=True, exist_ok=True)
    records = load_records()
    used_issues = {(k["condition"], k["task_id"], k["issue_id"])
                   for k in map(json.loads, open(LAB / "key.jsonl")) if k["kind"] == "issue"}
    used_pairs = {(k["task_id"], k["issue_id"], k["comment_id"]) for k in map(json.loads, open(LAB / "pairs_key.jsonl"))}
    rng = random.Random(SEED)
    runs, issues, pairs = {}, [], []
    for cond, name in RUNS.items():
        d = Path("results") / name
        if "split: dev" not in (d / "config.yaml").read_text():
            sys.exit(f"{name} is not a dev run (invariant 2).")
        rev = {r["task_id"]: r for r in map(json.loads, open(d / "reviews.jsonl"))}
        jud = {r["task_id"]: r for r in map(json.loads, open(d / f"judgments_{JUDGE}.jsonl"))}
        assert all(r["judge_version"] == "v7" for r in jud.values())
        runs[cond] = (rev, jud)
        cells = {l: [] for l in ("CONFIRMED", "PLAUSIBLE", "FABRICATED")}
        pp = {k: [] for k in PAIRS_PER_CONDITION}
        for t, r in jud.items():
            if t in TUNING_PRS:
                continue
            for j in r["judgments"]:
                if j["label"] in cells and j.get("check") and j["check"]["label"] \
                        and (cond, t, j["issue_id"]) not in used_issues:
                    cells[j["label"]].append({"kind": "issue", "condition": cond, "task_id": t,
                                              "issue_id": j["issue_id"], "v7_label": j["label"],
                                              "v7_check": j["check"]["label"]})
                for v in j["verifications"]:
                    if (t, j["issue_id"], v["comment_id"]) in used_pairs or v["same_change"] is None:
                        continue
                    k = "v7_match" if v["same_change"] else "v7_rejected"
                    pp[k].append({"kind": k, "condition": cond, "task_id": t,
                                  "issue_id": j["issue_id"], "comment_id": v["comment_id"]})
        for pool in cells.values():
            issues += rng.sample(pool, min(ISSUES_PER_CELL, len(pool)))
        for k, n in PAIRS_PER_CONDITION.items():
            pairs += rng.sample(pp[k], min(n, len(pp[k])))
    order = random.Random(ORDER_SEED)
    order.shuffle(issues)
    order.shuffle(pairs)

    def get_issue(k):
        return Issue(**next(x for x in runs[k["condition"]][0][k["task_id"]]["consolidated"]
                            if x["id"] == k["issue_id"]))

    parts = ["# Held-out correctness check", ""]
    for n, k in enumerate(issues, 1):
        rec, i = records[k["task_id"]], get_issue(k)
        k["item"] = n
        parts += ["---", f"## Item {n:02d} (issue)",
                  f"**Worktree (code after the PR):** `worktrees/{k['task_id']}`  ",
                  f"**PR:** {rec.input.repo}: {rec.input.title}  ",
                  f"**Changed files:** {', '.join(f'`{f}`' for f in rec.input.changed_files[:12])}", "",
                  "### Automated issue", render_issue("I", i), "",
                  "### Code at the issue", code_window(checkout(rec), rec.input.diff, i.file,
                                                       i.start_line, i.end_line or i.start_line), ""]
    (OUT / "issues.md").write_text("\n".join(parts) + "\n")

    parts = [PAIR_GUIDE.replace("`pairs.csv`", "your answers file").replace(
        " Don't open `pairs_key.jsonl` until you're done.", "")]
    for n, p in enumerate(pairs, 1):
        rec, i = records[p["task_id"]], get_issue(p)
        p["pair"] = n
        c = next(c for c in rec.truth.comments if c.comment_id == p["comment_id"])
        line = comment_line(c, runs[p["condition"]][1][p["task_id"]]["relocated"])
        scope = hunk_scope(c.diff_hunk)
        ilines = f"{i.start_line}" if i.end_line is None else f"{i.start_line}-{i.end_line}"
        parts += ["---", f"## Pair {n:02d}", f"*PR: {rec.input.repo}: {rec.input.title}*", "",
                  f"### Human comment (`{c.file}`, " + (f"line {line}" if line is not None else "outdated")
                  + (f", in `{scope}`" if scope else "") + ")",
                  "> " + c.body.strip().replace("\n", "\n> "), "",
                  "<details><summary>code the reviewer was looking at</summary>", "", "```diff",
                  hunk_tail(c.diff_hunk, 8).strip("\n"), "```", "</details>", "",
                  f"### Generated issue (`{i.file}`, line {ilines})", i.description.strip(), "",
                  "<details><summary>code it quotes</summary>", "", "```",
                  "\n".join(i.evidence.rstrip().splitlines()[:6]), "```", "</details>", ""]
    (OUT / "pairs.md").write_text("\n".join(parts) + "\n")

    with open(OUT / "key.jsonl", "w") as f:
        f.writelines(json.dumps(k) + "\n" for k in issues + pairs)
    for name, head in (("claude_issue_labels.csv", "item,label,confidence,reason"),
                       ("claude_pair_labels.csv", "pair,answer,notes")):
        (OUT / name).write_text(head + "\n")
    print(f"{len(issues)} issues, {len(pairs)} pairs -> {OUT}")


if __name__ == "__main__":
    main()
