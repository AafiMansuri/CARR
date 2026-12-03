"""Score judge v7 against the blind annotator on the HELD-OUT sample. Free.

  uv run python scripts/heldout_agreement.py

Correctness: v7's claim check (P/F) vs. the annotator's P/F on the held-out issues:
  agreement, Cohen's kappa, F found, P kept, per v7 label.
Matching: v7's verifier vs. the annotator's Y/N on the held-out pairs (U counted, not used):
  match precision (v7 matches the annotator calls Y), rejections the annotator calls Y.
Pass bar (roadmap, agreed Dec 2): match precision >= 75%, correctness kappa >= 0.6.
"""

import csv
import json
from pathlib import Path

D = Path("results/heldout")


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main() -> None:
    key = list(map(json.loads, open(D / "key.jsonl")))
    lab = {int(r["item"]): r["label"].strip().upper()[:1] for r in csv.DictReader(open(D / "claude_issue_labels.csv"))}
    ans = {int(r["pair"]): r["answer"].strip().upper()[:1] for r in csv.DictReader(open(D / "claude_pair_labels.csv"))}

    items = [(k, lab[k["item"]]) for k in key if k["kind"] == "issue" and lab.get(k["item"]) in ("P", "F")]
    if items:
        cp = [(k["v7_check"] == "FABRICATED", a == "F") for k, a in items]
        print(f"correctness (n={len(cp)}): agreement {sum(a == b for a, b in cp) / len(cp):.2f}, "
              f"kappa {kappa(cp):.2f}  [bar >= 0.6]")
        print(f"  F found {sum(a and b for a, b in cp)}/{sum(b for _, b in cp)}   "
              f"P kept {sum(not a and not b for a, b in cp)}/{sum(not b for _, b in cp)}")
        for l in ("CONFIRMED", "PLAUSIBLE", "FABRICATED"):
            sub = [a for k, a in items if k["v7_label"] == l]
            print(f"  v7 {l:10s}: annotator F {sum(a == 'F' for a in sub)}/{len(sub)}")

    pairs = [(k, ans.get(k["pair"], "")) for k in key if k["kind"] != "issue"]
    yn = [(k["kind"] == "v7_match", a == "Y") for k, a in pairs if a in ("Y", "N")]
    unsure = sum(a == "U" for _, a in pairs)
    if yn:
        acc = [h for j, h in yn if j]
        rej = [h for j, h in yn if not j]
        print(f"\nmatching (n={len(yn)} Y/N, {unsure} unsure):")
        print(f"  match precision {sum(acc)}/{len(acc)} = {sum(acc) / max(1, len(acc)):.2f}  [bar >= 0.75]")
        print(f"  rejected but annotator Y: {sum(rej)}/{len(rej)}")
        print(f"  kappa {kappa(yn):.2f}")


if __name__ == "__main__":
    main()
