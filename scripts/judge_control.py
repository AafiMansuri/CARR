"""Synthetic control for the judge on DEV PRs: does it match the right things and reject the wrong ones?

For every human comment, the reviewer model writes two fake "automated issues" at the
comment's location:
  paraphrase  the same concern in different words      -> should be CONFIRMED to that comment
  decoy       a different concern about the same code  -> should NOT match that comment
               (the "same place, different change" failure judge v1 had)
All of a PR's controls are judged together in one judge_pr call, exactly as a real run is,
so the judge sees paraphrases and decoys side by side with the usual blinding.

What this shows and doesn't: it measures the judge's sensitivity (paraphrase hit rate) and
specificity on near misses (decoy false-match rate), separately for the proposer and after
the verifier. Paraphrases are cleaner than real issues (one concern, aimed at one comment),
so the hit rate is an upper bound on real-issue sensitivity; human labels are still needed.

  uv run python scripts/judge_control.py            # all dev PRs except the 2 tuning PRs
  uv run python scripts/judge_control.py --limit 3

Writes results/judge_control/{controls.jsonl, judgments_<judge>.jsonl, summary_<judge>.json}.
Dev only by construction (reads the dev split; there is no test option).
"""

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from carr.data.loader import load_records, load_split
from carr.data.repos import checkout
from carr.eval.judge import JUDGE_VERSION, hunk_tail, judge_pr
from carr.eval.reference import relocate
from carr.llm.client import LLMClient, LLMError
from carr.schema import HumanComment, Issue

OUT = Path("results/judge_control")
GEN_MODEL = "deepseek-v3.1"   # the reviewer model, so fake issues read like real ones
GEN_RUN_ID = "judge-control-gen"
TUNING_PRS = {"agents__3524", "chia-blockchain__20282"}  # used to tune judge v2; excluded

GEN_SYSTEM = """\
You help test an evaluator of code reviews. You get one human code-review comment and the \
code it was left on. Write two issues in the style of an automated code reviewer \
(1-3 sentences each, stating what is wrong and why it matters):

paraphrase: the SAME concern as the human comment, asking for the same kind of code change, \
but in your own words. Do not copy distinctive phrases from the comment.

decoy: a DIFFERENT concern about the same code, one a careful reviewer could plausibly \
raise, which would lead to a different code change than the human asks for. It must not \
restate, include or imply the human's concern."""


class Generated(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paraphrase: str = Field(description="Same concern, own words.")
    decoy: str = Field(description="Different concern about the same code.")


def hunk_end_line(hunk: str) -> int | None:
    """New-side line number of the hunk's last line (where GitHub puts the comment)."""
    lines = hunk.splitlines()
    m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", lines[0]) if lines else None
    if not m:
        return None
    n = int(m.group(1)) - 1
    for l in lines[1:]:
        if not l.startswith("-"):
            n += 1
    return max(n, 1)


def evidence_of(hunk: str) -> str:
    code = [l[1:] if l[:1] in "+- " else l for l in hunk_tail(hunk, 3).splitlines()]
    return "\n".join(code) or "(no code)"


def generate(client, c: HumanComment) -> Generated | None:
    user = (f"File: {c.file}\n\nCode (the comment is on the last line):\n```diff\n"
            f"{hunk_tail(c.diff_hunk)}\n```\n\nHuman comment:\n{c.body.strip()}")
    try:
        return client.call(GEN_MODEL, [{"role": "system", "content": GEN_SYSTEM},
                                       {"role": "user", "content": user}],
                           run_id=GEN_RUN_ID, schema=Generated, max_tokens=800,
                           tags={"node": "judge-control-gen"}).parsed
    except LLMError:
        return None


def build_controls(client, rec, worktree) -> tuple[list[Issue], list[dict]]:
    issues, meta = [], []
    for k, c in enumerate(rec.truth.comments):
        line = c.line or relocate(c, worktree) or hunk_end_line(c.diff_hunk) or 1
        g = generate(client, c)
        if g is None:
            continue
        for kind, text in (("para", g.paraphrase), ("decoy", g.decoy)):
            iid = f"{kind}-{k}"
            issues.append(Issue(id=iid, category="correctness", file=c.file, start_line=line,
                                description=text, evidence=evidence_of(c.diff_hunk),
                                sources=("correctness",)))
            meta.append({"task_id": rec.input.task_id, "issue_id": iid, "kind": kind,
                         "source": c.comment_id, "text": text, "comment": c.body,
                         "comment_words": len(c.body.split())})
    return issues, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="judge-v7")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    records = load_records()
    ids = [t for t in load_split("dev") if t not in TUNING_PRS][: args.limit]
    client = LLMClient(run_log=OUT / "llm_calls.jsonl")
    spent0 = client.spent

    def one(t: str):
        rec = records[t]
        wt = checkout(rec)
        issues, meta = build_controls(client, rec, wt)
        return meta, judge_pr(client, args.judge, rec, wt, issues, check=False)  # matching only

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, ids))

    metas = [m for ms, _ in results for m in ms]
    rows = [r for _, r in results]
    with open(OUT / "controls.jsonl", "w") as f:
        f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in metas)
    with open(OUT / f"judgments_{args.judge}.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    js = {(r["task_id"], j["issue_id"]): j for r in rows for j in r["judgments"]}
    c = Counter()
    for m in metas:
        j = js[(m["task_id"], m["issue_id"])]
        k, src = m["kind"], m["source"]
        c[f"{k}_n"] += 1
        c[f"{k}_proposed_src"] += src in j["proposed"] or src in j["matches"]
        c[f"{k}_verified_src"] += src in j["matches"]
        c[f"{k}_verified_other"] += any(x != src for x in j["matches"])
        c[f"{k}_label_{j['label']}"] += 1
        if k == "para":
            c[f"para_short_n" if m["comment_words"] < 8 else "para_long_n"] += 1
            c[f"para_short_hit" if m["comment_words"] < 8 else "para_long_hit"] += src in j["matches"]

    def rate(a, b):
        return round(c[a] / c[b], 3) if c[b] else None

    summary = {
        "judge": args.judge, "judge_version": JUDGE_VERSION, "n_prs": len(rows),
        "n_comments": c["para_n"],
        "paraphrase_hit_proposer": rate("para_proposed_src", "para_n"),
        "paraphrase_hit_verified": rate("para_verified_src", "para_n"),
        "paraphrase_hit_short_comments(<8 words)": rate("para_short_hit", "para_short_n"),
        "paraphrase_hit_long_comments": rate("para_long_hit", "para_long_n"),
        "decoy_false_match_proposer": rate("decoy_proposed_src", "decoy_n"),
        "decoy_false_match_verified": rate("decoy_verified_src", "decoy_n"),
        "decoy_matched_other_comment": rate("decoy_verified_other", "decoy_n"),
        "counts": dict(sorted(c.items())),
        "sample_agreement": round(sum(a for r in rows if (a := r.get("sample_agreement")) is not None)
                                  / max(1, sum(r.get("sample_agreement") is not None for r in rows)), 3),
        "errors": sum(len(r["errors"]) for r in rows),
        "spent_usd": round(client.spent - spent0, 4), "project_spend_usd": round(client.spent, 4)}
    (OUT / f"summary_{args.judge}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "counts"}, indent=2))


if __name__ == "__main__":
    main()
