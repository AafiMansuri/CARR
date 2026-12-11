"""Error taxonomy: what kind of comment each human review comment is, and where the AI lost it.

  uv run python scripts/comment_taxonomy.py label --allow-test     # paid, cached (~$1)
  uv run python scripts/comment_taxonomy.py analyse --allow-test   # free

label    Labels every human comment of the dev and test splits ONCE, from the comment and the
         code it was left on only. No AI review output is shown, so the labels are the same
         for every setup and cannot favour one (approved Dec 7; test comments read with the
         author's explicit OK, nothing is tuned on them). Model: the judge's family.
analyse  For each split and setup: recall on all / reachable / catchable comments (catchable
         = reachable and actionable, i.e. asks for a change or reports a problem), recall by
         comment kind, the stage where each missed reachable comment was lost (same stages as
         scripts/trace_comments.py), and valid (non-false) AI issues per PR.

Writes results/taxonomy/{labels.jsonl, summary.json, calls.jsonl}.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from carr.data.loader import load_records, load_split
from carr.eval.judge import hunk_tail
from carr.eval.metrics import comment_line
from carr.llm.client import LLMClient, LLMError

OUT = Path("results/taxonomy")
MODEL = "gpt-5.4-mini-medium"
RUN_ID = "taxonomy-v1"
JUDGE = "judge-v7"
SETUPS = {"dev": ["A", "A_r1", "B", "C", "O"], "test": ["A", "B", "C"]}
K = 10   # "nearby": an AI issue within K lines (as in the location proxy)

Kind = Literal["bug", "design", "style", "docs", "tests", "question", "praise", "other"]

SYSTEM = """\
You classify one comment that a human left while reviewing a pull request. You see the \
comment and the end of the code it was left on (a diff hunk: + added, - removed).

kind (pick the single best fit):
- bug: reports a defect: wrong behaviour, crash, missing check, broken edge case, wrong value.
- design: suggests a different approach, structure, API, data structure or algorithm, or \
questions whether the change is the right one, without claiming the code is broken.
- style: readability, naming, formatting, simplification, de-indenting, idiom, typos.
- docs: asks for or about documentation, docstrings, code comments, changelog.
- tests: asks for tests or comments on tests.
- question: a genuine question to understand the code or the motivation ("why do we need X?"), \
not a disguised request.
- praise: approval, thanks, acknowledgement, agreement, "looks good", noting something is fine.
- other: anything else (process, out-of-scope remarks, links).

actionable: true if the comment asks for a code change or reports a problem that would need one \
(including a request phrased as a question). False for praise, pure questions and remarks.

automated: true if the comment was clearly written by a bot or automated review tool (e.g. a \
"Spotted by" footer, a tool signature, or a templated format)."""


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Kind
    actionable: bool
    automated: bool
    reason: str = Field(description="One short sentence.")


def label(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = load_records()
    client = LLMClient(run_log=OUT / "calls.jsonl")
    spent0 = client.spent
    jobs = [(split, t, c) for split in ("dev", "test") for t in load_split(split)
            for c in records[t].truth.comments]

    def one(job):
        split, t, c = job
        user = (f"File: {c.file}\n\nCode the comment was left on (it is on the last line):\n"
                f"```diff\n{hunk_tail(c.diff_hunk, 12)}\n```\n\nComment:\n{c.body.strip()}")
        try:
            r = client.call(MODEL, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                            run_id=RUN_ID, schema=Label, max_tokens=2000, tags={"node": "taxonomy", "task_id": t})
            lab = r.parsed.model_dump()
        except LLMError as e:
            lab = {"kind": None, "actionable": None, "automated": None, "reason": f"error: {e}"[:200]}
        return {"split": split, "task_id": t, "comment_id": c.comment_id, **lab}

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, jobs))
    with open(OUT / "labels.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    bad = sum(r["kind"] is None for r in rows)
    print(f"{len(rows)} comments labelled ({bad} failed) | ${client.spent - spent0:.3f} "
          f"(project ${client.spent:.2f}) -> {OUT}/labels.jsonl")


def loss_stage(h, line, rev, jud, mat) -> str:
    """Same stages as scripts/trace_comments.py, for one human comment of one run."""
    if mat["consolidated"]["humans"][h.comment_id] == "CAUGHT":
        return "caught"
    if line is None:
        return "code gone"
    nearby = []
    for i in rev["drafts"]:
        if i["file"] != h.file:
            continue
        lo, hi = i["start_line"], i["end_line"] or i["start_line"]
        if (0 if lo <= line <= hi else min(abs(line - lo), abs(line - hi))) <= K:
            nearby.append(i["id"])
    if not nearby:
        return "no nearby issue"
    cons = {i["id"] for i in rev["consolidated"]}
    final = {i["id"] for i in rev["final"]}
    jmap = {j["issue_id"]: j for j in jud["judgments"]}
    kept = [i for i in nearby if i in final]
    if not kept:
        return "merged away" if not any(i in cons for i in nearby) else "dropped by critique"
    if any(any(v["comment_id"] == h.comment_id for v in jmap.get(i, {}).get("verifications", []))
           for i in kept):
        return "verifier: different change"
    return "not shortlisted (different topic)"


def analyse(args) -> None:
    records = load_records()
    labels = {(r["task_id"], r["comment_id"]): r for r in map(json.loads, open(OUT / "labels.jsonl"))}
    summary = {}
    for split, setups in SETUPS.items():
        summary[split] = {}
        for s in setups:
            name = f"{split}_{s}_deepseek"
            d = Path("results") / name
            if not (d / f"matches_{JUDGE}.jsonl").exists():
                continue
            rev = {r["task_id"]: r for r in map(json.loads, open(d / "reviews.jsonl"))}
            jud = {r["task_id"]: r for r in map(json.loads, open(d / f"judgments_{JUDGE}.jsonl"))}
            mat = {r["task_id"]: r for r in map(json.loads, open(d / f"matches_{JUDGE}.jsonl"))}
            n = Counter(); hit = Counter(); kind_n = Counter(); kind_hit = Counter(); stage = Counter()
            valid = 0
            for t in rev:
                for h in records[t].truth.comments:
                    lab = labels[(t, h.comment_id)]
                    caught = mat[t]["consolidated"]["humans"][h.comment_id] == "CAUGHT"
                    line = comment_line(h, jud[t]["relocated"])
                    groups = ["all"]
                    if line is not None:
                        groups.append("reachable")
                        if lab["actionable"] and not lab["automated"]:
                            groups.append("catchable")
                    for g in groups:
                        n[g] += 1; hit[g] += caught
                    if line is not None:
                        kind_n[lab["kind"]] += 1; kind_hit[lab["kind"]] += caught
                    st = loss_stage(h, line, rev[t], jud[t], mat[t])
                    if "catchable" in groups:
                        stage[st] += 1
                    if line is None:
                        n["gone"] += 1; hit["gone"] += caught
                valid += sum(1 for s_ in mat[t]["consolidated"]["issues"].values() if s_ != "FABRICATED")
            summary[split][s] = {
                "recall": {g: [hit[g], n[g], round(hit[g] / n[g], 3) if n[g] else None]
                           for g in ("all", "reachable", "catchable", "gone")},
                "recall_by_kind_reachable": {k: [kind_hit[k], kind_n[k]] for k in kind_n},
                "catchable_comments_by_stage": dict(stage.most_common()),
                "valid_issues_per_pr": round(valid / len(rev), 2),
            }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    for split in summary:
        lab = [r for r in labels.values() if r["split"] == split]
        print(f"\n=== {split}: {len(lab)} comments | kinds {dict(Counter(r['kind'] for r in lab).most_common())}")
        print(f"    actionable {sum(bool(r['actionable']) for r in lab)}, automated {sum(bool(r['automated']) for r in lab)}")
        for s, m in summary[split].items():
            r = m["recall"]
            print(f"  {s:5s} recall all {r['all'][2]:.3f} ({r['all'][0]}/{r['all'][1]})  reachable "
                  f"{r['reachable'][2]:.3f} ({r['reachable'][0]}/{r['reachable'][1]})  catchable "
                  f"{r['catchable'][2]:.3f} ({r['catchable'][0]}/{r['catchable'][1]})  valid issues/PR {m['valid_issues_per_pr']}")
        first = next(iter(summary[split].values()))
        print("  reachable recall by kind (" + ", ".join(summary[split]) + "):")
        for k in sorted(first["recall_by_kind_reachable"], key=lambda k: -first["recall_by_kind_reachable"][k][1]):
            cells = [f"{m['recall_by_kind_reachable'].get(k, [0, 0])[0]}/{m['recall_by_kind_reachable'].get(k, [0, 0])[1]}"
                     for m in summary[split].values()]
            print(f"    {k:9s} " + "  ".join(cells))
        print("  where catchable comments were lost:")
        for s, m in summary[split].items():
            print(f"    {s:5s} {m['catchable_comments_by_stage']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("label", "analyse"))
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if not args.allow_test:
        sys.exit("Labels and analyses TEST comments too: pass --allow-test (invariant 2, approved Dec 7).")
    (label if args.step == "label" else analyse)(args)


if __name__ == "__main__":
    main()
