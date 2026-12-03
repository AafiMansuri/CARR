"""Choose judge v7's models on the TUNING labels (dev only). Paid, cached; ~$1-3 in all.

  uv run python scripts/judge_tune.py                       # all candidate models
  uv run python scripts/judge_tune.py --models gpt-5-mini-low

Runs only the two stages v7 changes, on items that already have reference labels:
  check   check_issue on the 36 issue items of the labelling sheet
          vs. the blind Claude correctness labels (results/labelling/claude_labels.csv)
  verify  verify_pair on the 30 pairs of the pair sheet
          vs. the author's AI-assisted (Claude) answers (results/labelling/pairs.csv; U skipped)

Pass bar (roadmap, agreed Dec 2): verifier match precision >= 75%, correctness kappa >= 0.6;
the paraphrase control (scripts/judge_control.py) must keep >= 80% hits. These are TUNING
numbers: the reported ones come from a fresh held-out sample, labelled after v7 is fixed.

Writes results/judge_tune/<model>.jsonl (every verdict) and summary.json.
"""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from carr.data.loader import load_records
from carr.data.repos import checkout
from carr.eval.judge import check_issue, verify_pair
from carr.llm.client import LLMClient
from carr.schema import Issue

LAB = Path("results/labelling")
OUT = Path("results/judge_tune")
RUNS = {"A": "dev_A_deepseek", "B": "dev_B_deepseek", "C": "dev_C_deepseek"}
CANDIDATES = ["gpt-5-mini-low", "gpt-5-mini-medium", "gpt-5.4-mini-medium", "gpt-5.1-low"]


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=CANDIDATES)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    records = load_records()
    reviews = {c: {r["task_id"]: r for r in map(json.loads, open(f"results/{n}/reviews.jsonl"))}
               for c, n in RUNS.items()}

    def get_issue(k):
        return Issue(**next(x for x in reviews[k["condition"]][k["task_id"]]["consolidated"]
                            if x["id"] == k["issue_id"]))

    items = [k for k in map(json.loads, open(LAB / "key.jsonl")) if k["kind"] == "issue"]
    claude = {int(r["item"]): r["label"].strip() == "F" for r in csv.DictReader(open(LAB / "claude_labels.csv"))}
    pairs = list(map(json.loads, open(LAB / "pairs_key.jsonl")))
    answers = {int(r["pair"]): r["answer"].strip().upper()[:1] for r in csv.DictReader(open(LAB / "pairs.csv"))}

    summary = {}
    for model in args.models:
        client = LLMClient(run_log=OUT / f"calls_{model}.jsonl")
        spent0 = client.spent

        def check(k):
            rec = records[k["task_id"]]
            chk, _ = check_issue(client, model, rec, checkout(rec), get_issue(k), {"node": "tune"})
            return {"stage": "check", "item": k["item"], "ref_F": claude[k["item"]],
                    "judge_v6": k["judge_label"], "label": chk.label,
                    "claims": [c.model_dump() for c in chk.claims]}

        def verify(p):
            rec = records[p["task_id"]]
            c = next(c for c in rec.truth.comments if c.comment_id == p["comment_id"])
            v, _ = verify_pair(client, model, c, get_issue(p), {"node": "tune"})
            return {"stage": "verify", "pair": p["pair"], "kind": p["kind"], "ref": answers[p["pair"]],
                    "same_change": v.same_change, "human_asks": v.human_asks, "issue_asks": v.issue_asks}

        with ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(check, items)) + list(pool.map(verify, pairs))
        with open(OUT / f"{model}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

        chk = [r for r in rows if r["stage"] == "check" and r["label"] is not None]
        cp = [(r["label"] == "FABRICATED", r["ref_F"]) for r in chk]
        ver = [r for r in rows if r["stage"] == "verify" and r["ref"] in "YN" and r["same_change"] is not None]
        vp = [(r["same_change"], r["ref"] == "Y") for r in ver]
        acc = [h for j, h in vp if j]
        s = {
            "check_n": len(chk), "check_failed": sum(r["stage"] == "check" and r["label"] is None for r in rows),
            "check_agree": round(sum(a == b for a, b in cp) / len(cp), 3) if cp else None,
            "check_kappa": round(kappa(cp), 3),
            "check_F_rate": round(sum(a for a, _ in cp) / len(cp), 3) if cp else None,
            "check_F_recall": f"{sum(a and b for a, b in cp)}/{sum(b for _, b in cp)}",
            "check_P_kept": f"{sum(not a and not b for a, b in cp)}/{sum(not b for _, b in cp)}",
            "verify_n": len(vp), "verify_accepted": len(acc),
            "verify_precision": f"{sum(acc)}/{len(acc)}",
            "verify_recall": f"{sum(j and h for j, h in vp)}/{sum(h for _, h in vp)}",
            "verify_kappa": round(kappa(vp), 3),
            "cost_usd": round(client.spent - spent0, 4),
        }
        summary[model] = s
        print(f"\n== {model}  (${s['cost_usd']:.3f})")
        print(f"  check : agree {s['check_agree']}  kappa {s['check_kappa']}  F rate {s['check_F_rate']}  "
              f"F found {s['check_F_recall']}  P kept {s['check_P_kept']}  failed {s['check_failed']}")
        print(f"  verify: precision {s['verify_precision']}  recall {s['verify_recall']}  "
              f"kappa {s['verify_kappa']}  (n={s['verify_n']})")
    prev = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}
    (OUT / "summary.json").write_text(json.dumps({**prev, **summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
