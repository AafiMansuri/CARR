"""Build the blind PAIR sheet for human validation of the judge's matching (DEV runs only). Free.

  uv run python scripts/make_pair_sheet.py

One question per pair: does the generated issue ask for the same change as the human
comment? (Yes / No / Unsure). No code debugging needed; the labeller compares two requests.

Pairs, sampled with a fixed seed from the judged dev runs of A, B and C v2 (judge v6):
  judge_yes       the judge matched them (verified)              -> tests match precision
  judge_no_near   judge says the comment was MISSED, but this issue is the closest one
                  (same file, <= 5 lines away)                    -> tests missed matches
  judge_no_veri   the proposer matched them, the verifier rejected -> tests the verifier
The sheet shows none of this; it is in pairs_key.jsonl (don't open it until done).
Tuning PRs of the judge are excluded. Correctness (PLAUSIBLE vs FABRICATED) is not asked
here: it needs code expertise and is cross-checked separately by a second LLM annotator.

Writes results/labelling/{pairs.md, pairs.csv, pairs_key.jsonl}; refuses to overwrite a
pairs.csv that already has answers.
"""

import csv
import json
import random
import sys
from pathlib import Path

from carr.data.loader import load_records
from carr.eval.judge import hunk_scope, hunk_tail
from carr.eval.metrics import comment_line
from carr.schema import Issue

RUNS = {"A": "dev_A_deepseek", "B": "dev_B_deepseek", "C": "dev_C_deepseek"}
JUDGE = "gpt-5-mini-low"
OUT = Path("results/labelling")
SEED, ORDER_SEED = 6180, 61803
PER_CONDITION = {"judge_yes": 5, "judge_no_near": 3, "judge_no_veri": 2}   # x 3 conditions = 30
EXTRA = 2                      # topped up from other conditions if one runs short
TUNING_PRS = {"agents__3524", "chia-blockchain__20282"}
HUNK_LINES = 8
EVIDENCE_LINES = 6

GUIDE = """\
# Judge check: does the issue ask for the same change as the comment?

For each pair, write `Y`, `N` or `U` in the `answer` column of `pairs.csv`
(and anything worth saying in `notes`). Don't open `pairs_key.jsonl` until you're done.

You are **not** checking whether the code is buggy. Only compare the two requests:
would the developer make the same kind of edit for both?

- **Y (yes):** same change, even if worded differently or one is broader. If the human
  asks for two things and the issue asks for one of them, that is still `Y`.
- **N (no):** they share a file, function or topic but ask for different edits. Generic
  advice ("add tests") against a specific request is `N`.
- **U (unsure):** you can't tell. That's a valid answer; don't force a guess.

Examples:
- Human: *"This loop will spin forever when there are no peers. You probably meant
  `break`."* / Issue: *"`continue` when `num_peers == 0` causes an infinite loop; exit
  instead."* -> **Y** (both: stop the loop spinning when there are no peers).
- Human: *"Please add a docstring explaining what `max_tx_cost` is for."* / Issue:
  *"`max_tx_cost` is never validated; a negative value breaks the cost check."* -> **N**
  (documentation vs. input validation).

The code shown under each comment is only there to orient you; comments were written on an
earlier version of the PR, so it may already be changed.
"""


def load(name):
    d = Path("results") / name
    if "split: dev" not in (d / "config.yaml").read_text():
        sys.exit(f"{name} is not a dev run (invariant 2).")
    rev = {r["task_id"]: r for r in map(json.loads, open(d / "reviews.jsonl"))}
    jud = {r["task_id"]: r for r in map(json.loads, open(d / f"judgments_{JUDGE}.jsonl"))}
    mat = {r["task_id"]: r for r in map(json.loads, open(d / f"matches_{JUDGE}.jsonl"))}
    return rev, jud, mat


def candidates(cond, rev, jud, mat, records):
    out = {k: [] for k in PER_CONDITION}
    for t, j in jud.items():
        if t in TUNING_PRS:
            continue
        issues = {x["id"]: x for x in rev[t]["consolidated"]}
        comments = {c.comment_id: c for c in records[t].truth.comments}
        for x in j["judgments"]:
            for cid in x["matches"]:
                out["judge_yes"].append((t, x["issue_id"], cid))
            for cid in set(x["proposed"]) - set(x["matches"]):
                out["judge_no_veri"].append((t, x["issue_id"], cid))
        m = mat[t]["consolidated"]
        for cid in m["proxy5_hits"]:
            if m["humans"][cid] != "MISSED":
                continue
            c = comments[cid]
            line = comment_line(c, j["relocated"])
            near = [(min(abs(line - i["start_line"]), abs(line - (i["end_line"] or i["start_line"])))
                     if not (i["start_line"] <= line <= (i["end_line"] or i["start_line"])) else 0, i["id"])
                    for i in issues.values() if i["file"] == c.file]
            if near:
                out["judge_no_near"].append((t, min(near)[1], cid))
    return {k: [{"condition": cond, "kind": k, "task_id": t, "issue_id": i, "comment_id": c}
                for t, i, c in sorted(set(v))] for k, v in out.items()}


def main() -> None:
    csv_path = OUT / "pairs.csv"
    if csv_path.exists() and any(r.get("answer") for r in csv.DictReader(open(csv_path))):
        sys.exit(f"{csv_path} already has answers; move it away before regenerating.")
    OUT.mkdir(parents=True, exist_ok=True)
    records = load_records()
    rng = random.Random(SEED)
    runs = {c: load(n) for c, n in RUNS.items()}
    pools = {c: candidates(c, *runs[c], records) for c in RUNS}

    chosen, seen = [], set()
    for kind, n in PER_CONDITION.items():
        short = 0
        for c in RUNS:
            pool = [p for p in pools[c][kind] if (p["task_id"], p["issue_id"], p["comment_id"]) not in seen]
            take = rng.sample(pool, min(n, len(pool)))
            short += n - len(take)
            chosen += take
            seen |= {(p["task_id"], p["issue_id"], p["comment_id"]) for p in take}
        # top up a short stratum from whatever is left in other conditions
        rest = [p for c in RUNS for p in pools[c][kind]
                if (p["task_id"], p["issue_id"], p["comment_id"]) not in seen]
        extra = rng.sample(rest, min(short, EXTRA, len(rest)))
        chosen += extra
    random.Random(ORDER_SEED).shuffle(chosen)

    parts, key = [GUIDE], []
    for n, p in enumerate(chosen, 1):
        rec = records[p["task_id"]]
        rev, jud, _ = runs[p["condition"]]
        c = next(c for c in rec.truth.comments if c.comment_id == p["comment_id"])
        i = Issue(**next(x for x in rev[p["task_id"]]["consolidated"] if x["id"] == p["issue_id"]))
        line = comment_line(c, jud[p["task_id"]]["relocated"])
        scope = hunk_scope(c.diff_hunk)
        hunk = hunk_tail(c.diff_hunk, HUNK_LINES).strip("\n")
        ev = "\n".join(i.evidence.rstrip().splitlines()[:EVIDENCE_LINES])
        ilines = f"{i.start_line}" if i.end_line is None else f"{i.start_line}-{i.end_line}"
        parts += ["---", f"## Pair {n:02d}", f"*PR: {rec.input.repo}: {rec.input.title}*", "",
                  f"### Human comment (`{c.file}`, "
                  + (f"line {line}" if line is not None else "outdated") + (f", in `{scope}`" if scope else "") + ")",
                  "> " + c.body.strip().replace("\n", "\n> "), "",
                  *(["<details><summary>code the reviewer was looking at</summary>", "",
                     "```diff", hunk, "```", "</details>", ""] if hunk.strip() else []),
                  f"### Generated issue (`{i.file}`, line {ilines})", i.description.strip(), "",
                  "<details><summary>code it quotes</summary>", "", "```", ev, "```", "</details>", "",
                  "**Same change?** Y / N / U", ""]
        key.append({"pair": n, **p})
    (OUT / "pairs.md").write_text("\n".join(parts) + "\n")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "answer", "notes"])
        w.writerows([[k["pair"], "", ""] for k in key])
    with open(OUT / "pairs_key.jsonl", "w") as f:
        f.writelines(json.dumps(k) + "\n" for k in key)
    print(f"{len(key)} pairs -> {OUT}/pairs.md (answers in pairs.csv)")


if __name__ == "__main__":
    main()
