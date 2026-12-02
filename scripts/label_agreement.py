"""Score your labels (results/labelling/labels.csv) against the judge (key.jsonl). Free.

  uv run python scripts/label_agreement.py            # all labelled rows
  uv run python scripts/label_agreement.py --first 16 # the pre-M2 sanity batch only

Issue items (you = reference, judge = prediction):
  - 3-way confusion matrix, raw agreement, Cohen's kappa
  - per judge label: how often you agree (e.g. "judge FABRICATED -> you F")
  - match agreement on items you both call CONFIRMED (same comment named?)
  - prevalence-weighted agreement: the sample is stratified (12 per label), so raw agreement
    over-weights rare labels; this reweights each (label, condition) stratum by how many
    issues the judge gave that label in that run, estimating agreement on the real mix.
Comment items (judge said MISSED, an issue was within 5 lines):
  - share you think were actually caught -> an estimate of the judge's missed matches.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

D = Path("results/labelling")
LABELS = ("CONFIRMED", "PLAUSIBLE", "FABRICATED")
SHORT = {"C": "CONFIRMED", "P": "PLAUSIBLE", "F": "FABRICATED"}
RUNS = {"A": "dev_A_deepseek", "B": "dev_B_deepseek", "C": "dev_C_deepseek"}
JUDGE = "gpt-5-mini-low"


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[l] * cb[l] for l in LABELS) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def ids(cell: str) -> set[str]:
    return {x.strip().upper() for x in cell.replace(",", ";").split(";")
            if x.strip() and x.strip().lower() != "none"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, help="only the first N items (e.g. 16 = sanity batch)")
    args = ap.parse_args()
    key = {k["item"]: k for k in map(json.loads, open(D / "key.jsonl"))}
    rows = [r for r in csv.DictReader(open(D / "labels.csv"))
            if not args.first or int(r["item"]) <= args.first]

    issue, comment, skipped = [], [], 0
    for r in rows:
        k = key[int(r["item"])]
        if k["kind"] == "issue":
            lab = SHORT.get(r["your_label"].strip().upper()[:1])
            if lab is None:
                skipped += 1
                continue
            issue.append((k, lab, ids(r["your_matches"])))
        else:
            if not r["your_matches"].strip():
                skipped += 1
                continue
            comment.append((k, ids(r["your_matches"])))
    print(f"{len(issue)} issue items, {len(comment)} comment items labelled ({skipped} blank, skipped)\n")

    if issue:
        pairs = [(you, k["judge_label"]) for k, you, _ in issue]
        print("confusion (rows = you, columns = judge):")
        print(f"{'':12s}" + "".join(f"{l[:4]:>8s}" for l in LABELS))
        for a in LABELS:
            print(f"{a:12s}" + "".join(f"{sum(p == (a, b) for p in pairs):8d}" for b in LABELS))
        agree = sum(a == b for a, b in pairs) / len(pairs)
        kp = kappa(pairs)
        print(f"\nraw agreement {agree:.2f} | Cohen's kappa {kp:.2f}" if kp is not None else "")
        for l in LABELS:
            sub = [you for k, you, _ in issue if k["judge_label"] == l]
            if sub:
                print(f"  judge {l:10s} -> you agree {sum(s == l for s in sub)}/{len(sub)}  "
                      f"(you said {dict(Counter(sub))})")
        both = [(k, m) for k, you, m in issue if you == "CONFIRMED" and k["judge_label"] == "CONFIRMED"]
        if both:
            same = sum(bool(set(k["judge_matches"]) & m) for k, m in both)
            print(f"  both CONFIRMED: same comment named in {same}/{len(both)}")

        # prevalence weights: how many issues carry each (judge label, condition) in the runs
        pop = Counter()
        for cond, name in RUNS.items():
            for l in open(Path("results") / name / f"judgments_{JUDGE}.jsonl"):
                for x in json.loads(l)["judgments"]:
                    pop[(x["label"], cond)] += 1
        cells = Counter((k["judge_label"], k["condition"]) for k, _, _ in issue)
        w = [(pop[(k["judge_label"], k["condition"])] / cells[(k["judge_label"], k["condition"])],
              you == k["judge_label"]) for k, you, _ in issue]
        print(f"  prevalence-weighted agreement {sum(a * b for a, b in w) / sum(a for a, _ in w):.2f}")

    if comment:
        caught = sum(bool(m) for _, m in comment)
        print(f"\ncomment items: you found a match in {caught}/{len(comment)} that the judge missed")
        for cond in RUNS:
            sub = [m for k, m in comment if k["condition"] == cond]
            if sub:
                print(f"  {cond}: {sum(bool(m) for m in sub)}/{len(sub)}")


if __name__ == "__main__":
    main()
