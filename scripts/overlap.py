"""Run-to-run agreement on which human comments get caught (judge v7). Free.

  uv run python scripts/overlap.py dev_A_deepseek dev_A_r1_deepseek dev_B_deepseek dev_C_deepseek

For every pair of runs (same split, same PRs): comments caught by each, by both, by only one,
overlap (Jaccard: both / either), recall gap, and a paired PR-bootstrap 95% CI for the gap.
Two runs of the SAME condition give the noise floor: how much catches change with nothing
changed. A condition difference means something only if it exceeds that floor.
"""

import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

JUDGE = "judge-v7"


def caught(run: str) -> dict[str, dict[str, bool]]:
    d = Path("results") / run
    if "split: test" in (d / "config.yaml").read_text() and "--allow-test" not in sys.argv:
        sys.exit(f"{run} is a TEST run; pass --allow-test (invariant 2).")
    return {r["task_id"]: {c: s == "CAUGHT" for c, s in r["consolidated"]["humans"].items()}
            for r in map(json.loads, open(d / f"matches_{JUDGE}.jsonl"))}


def gap_ci(x: dict, y: dict, n: int = 4000) -> tuple[float, float]:
    prs, rng, out = sorted(x), random.Random(0), []
    for _ in range(n):
        s = [rng.choice(prs) for _ in prs]
        den = sum(len(x[t]) for t in s)
        out.append((sum(sum(y[t].values()) - sum(x[t].values()) for t in s)) / den)
    return tuple(np.percentile(out, [2.5, 97.5]))


def main() -> None:
    runs = [a for a in sys.argv[1:] if not a.startswith("--")]
    data = {r: caught(r) for r in runs}
    for a, b in itertools.combinations(runs, 2):
        x, y = data[a], data[b]
        assert x.keys() == y.keys(), f"{a} and {b} cover different PRs"
        pairs = [(x[t][c], y[t][c]) for t in x for c in x[t]]
        both = sum(p and q for p, q in pairs)
        only_a = sum(p and not q for p, q in pairs)
        only_b = sum(q and not p for p, q in pairs)
        n = len(pairs)
        lo, hi = gap_ci(x, y)
        print(f"{a} vs {b}  (n={n} comments)\n"
              f"  caught {only_a + both} vs {only_b + both}; both {both}, only first {only_a}, "
              f"only second {only_b}; overlap {both / max(1, both + only_a + only_b):.2f}\n"
              f"  recall {(only_a + both) / n:.3f} vs {(only_b + both) / n:.3f}; "
              f"gap {(only_b - only_a) / n:+.3f} [{lo:+.3f}, {hi:+.3f}]\n")


if __name__ == "__main__":
    main()
