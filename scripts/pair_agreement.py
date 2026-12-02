"""Score your pair answers (results/labelling/pairs.csv) against the judge. Free.

  uv run python scripts/pair_agreement.py

  match precision   of the pairs the judge matched, how many you call Y
  missed matches    of the pairs the judge did NOT match, how many you call Y
                    (split: closest-issue pairs vs. verifier-rejected pairs)
  agreement, Cohen's kappa (yes/no; U answers are counted separately, not dropped silently)
"""

import csv
import json
from pathlib import Path

D = Path("results/labelling")


def main() -> None:
    key = {k["pair"]: k for k in map(json.loads, open(D / "pairs_key.jsonl"))}
    rows = [(key[int(r["pair"])], r["answer"].strip().upper()[:1])
            for r in csv.DictReader(open(D / "pairs.csv")) if r["answer"].strip()]
    unsure = [k for k, a in rows if a == "U"]
    bad = [k["pair"] for k, a in rows if a not in "YNU"]
    rows = [(k, a) for k, a in rows if a in "YN"]
    print(f"{len(rows)} Y/N answers, {len(unsure)} unsure" + (f", unreadable: {bad}" if bad else ""))
    if not rows:
        return
    judge = [(k["kind"] == "judge_yes", a == "Y") for k, a in rows]

    def share(kind):
        sub = [a == "Y" for k, a in rows if k["kind"] == kind]
        return f"{sum(sub)}/{len(sub)}" if sub else "n/a"

    print(f"  judge matched  -> you say Y: {share('judge_yes')}   (match precision)")
    print(f"  judge: missed, closest issue  -> you say Y: {share('judge_no_near')}")
    print(f"  judge: verifier rejected      -> you say Y: {share('judge_no_veri')}")
    n = len(judge)
    po = sum(j == h for j, h in judge) / n
    pj, ph = sum(j for j, _ in judge) / n, sum(h for _, h in judge) / n
    pe = pj * ph + (1 - pj) * (1 - ph)
    k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"  agreement {po:.2f} | Cohen's kappa {k:.2f} (n={n})")
    for kind in ("judge_yes", "judge_no_near", "judge_no_veri"):
        u = sum(x["kind"] == kind for x in unsure)
        if u:
            print(f"  unsure on {kind}: {u}")


if __name__ == "__main__":
    main()
