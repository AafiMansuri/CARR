"""Poster/report figures from scored runs (judge v7). Free.

  uv run python scripts/make_figures.py --split dev          # build/preview on dev
  uv run python scripts/make_figures.py --split test --allow-test

Reads results/<split>_{A,B,C}_deepseek/{metrics,per_pr,reviews,llm_calls}; writes
figures/<split>/*.png (and .pdf for the poster):
  recall_by_type     recall by condition x difficulty type, 95% bootstrap CIs (the key figure)
  overall            reachable recall and fabrication rate by condition (two panels, own axes)
  cost               reviewer cost per PR and mean context-bundle tokens (two panels)
  judge_validation   judge v6 vs v7 on the validation checks, with the pre-set bars
  noise_floor        overlap of caught comments between runs (dev; needs dev_A_r1_deepseek)
Colours: categorical slots 1-3 of the dataviz reference palette (validated as a 3-set).
--poster: Northeastern palette (A near-black, B grey, C Northeastern red; CVD-checked Dec 4,
min pair separation 13.6), larger text, 400 dpi, written to figures/<split>/poster/.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

JUDGE = "judge-v7"
CONDS = {"A": "A: diff only", "B": "B: static context", "C": "C: agentic retrieval"}
COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
NEU = {"A": "#2B2B2B", "B": "#A2AAAD", "C": "#C8102E"}   # --poster
V7 = COLOR["A"]
SHRINK = 1.0      # --poster: 0.7 -> same text on a smaller canvas, i.e. larger text on the poster
NARROW = {"judge_validation": (0.58, 0.95), "noise_floor": (0.6, 0.9)}   # --poster: half-width slots (w, h)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TYPES = {"Type1_Direct": "Type 1\ndirect", "Type2_Contextual": "Type 2\ncontextual",
         "Type3_Latent_Candidate": "Type 3\nlatent"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(split):
    out = {}
    for c in CONDS:
        d = Path("results") / f"{split}_{c}_deepseek"
        m = json.loads((d / f"metrics_{JUDGE}.json").read_text())
        assert m["judge_version"] == "v7", f"{d} not judged with v7"
        reviews = [json.loads(l) for l in open(d / "reviews.jsonl")]
        seen, cost = set(), 0.0
        for l in open(d / "llm_calls.jsonl"):
            r = json.loads(l)
            if r["key"] not in seen:      # each distinct call once (cached replays repeat it)
                seen.add(r["key"])
                cost += r["cost_usd"]
        tokens = [r["bundle"]["token_count"] for r in reviews if r.get("bundle")]
        out[c] = {"m": m["consolidated"], "n_prs": len(reviews), "cost_per_pr": cost / len(reviews),
                  "tokens": sum(tokens) / len(tokens) if tokens else 0}
    return out


def save(fig, out, name):
    if SHRINK != 1.0:   # poster: the poster's captions carry the titles
        for ax in fig.axes:
            ax.set_title(""); ax.set_title("", loc="left")
        w, h = NARROW.get(name, (SHRINK, SHRINK))
        fig.set_size_inches(fig.get_size_inches() * [w, h])
        fig.tight_layout()
    fig.savefig(out / f"{name}.png"); fig.savefig(out / f"{name}.pdf"); plt.close(fig)


def bars(ax, xs, vals, cis, color, width, label=None):
    err = [[v - lo for v, (lo, _) in zip(vals, cis)], [hi - v for v, (_, hi) in zip(vals, cis)]]
    b = ax.bar(xs, vals, width - 0.02, color=color, label=label, zorder=2)
    ax.errorbar(xs, vals, yerr=err, fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3, zorder=3)
    # value inside the bar's top, on a patch of the bar colour so the CI line doesn't cross it:
    # above the whisker it reads as the CI's value, not the bar's
    for x, v in zip(xs, vals):
        ax.text(x, v - 0.004, f"{v:.2f}", ha="center", va="top", fontsize=9, zorder=4,
                color=INK if color == COLOR["B"] else "white",
                bbox={"facecolor": color, "edgecolor": "none", "pad": 1.2})
    return b


def fig_by_type(R, out, split):
    fig, ax = plt.subplots(figsize=(8, 3.9 if SHRINK != 1.0 else 3.7))
    w = 0.26
    for k, c in enumerate(CONDS):
        rb = R[c]["m"]["recall_by_type"]
        xs = [i + (k - 1) * w for i in range(len(TYPES))]
        bars(ax, xs, [rb[t]["value"] for t in TYPES], [rb[t]["ci"] for t in TYPES], COLOR[c], w, CONDS[c])
    ns = R["A"]["m"]["recall_by_type"]
    names = TYPES if SHRINK == 1.0 else {   # poster: say where the evidence is
        "Type1_Direct": "Type 1:\nIn the diff", "Type2_Contextual": "Type 2:\nSame file",
        "Type3_Latent_Candidate": "Type 3:\nOther files"}
    ax.set_xticks(range(len(TYPES)), [f"{names[t]}\n(n={ns[t]['n']})" for t in TYPES])
    ax.set_ylabel("Recall" if SHRINK != 1.0 else "Recall of human review comments")
    ax.set_title(f"Recall by difficulty type ({split}, {R['A']['n_prs']} PRs, judge v7, 95% CI)",
                 loc="left", fontsize=12)
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=12, pad=30)
    top = max(R[c]["m"]["recall_by_type"][t]["ci"][1] for c in CONDS for t in TYPES)
    ax.set_ylim(0, top + 0.05)
    save(fig, out, "recall_by_type")


def fig_overall(R, out, split):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, key, title in ((axes[0], "recall_reachable", "Recall (reachable comments)"),
                           (axes[1], "fabrication_rate", "Fabrication rate (lower is better)")):
        for k, c in enumerate(CONDS):
            bars(ax, [k], [R[c]["m"][key]["value"]], [R[c]["m"][key]["ci"]], COLOR[c], 0.7)
        ax.set_xticks(range(3), list(CONDS))
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
    fig.suptitle(f"{split}, {R['A']['n_prs']} PRs, judge v7, 95% CI", x=0.01, ha="left", fontsize=10,
                 color=INK2)
    fig.tight_layout()
    save(fig, out, "overall")


def fig_cost(R, out, split):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, key, title, fmt in ((axes[0], "cost_per_pr", "Reviewer cost per PR (USD)", "${:.3f}"),
                                (axes[1], "tokens", "Context bundle size (tokens)", "{:,.0f}")):
        vals = [R[c][key] for c in CONDS]
        ax.bar(range(3), vals, 0.68, color=[COLOR[c] for c in CONDS], zorder=2)
        for k, v in enumerate(vals):
            ax.text(k, v * 1.02, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(3), list(CONDS))
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, max(vals) * 1.18)
    fig.suptitle(f"{split}, {R['A']['n_prs']} PRs (reviewer: DeepSeek V3.1; judging excluded)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, out, "cost")


def fig_judge(out):
    """Fixed numbers from the validation runs (roadmap Section 5, Dec 2-3). v6 values are from
    the tuning sheets (v6 was never re-tested on a held-out set); v7 from the held-out set,
    except the synthetic paraphrase/decoy control, which both versions ran."""
    rows = [("Match\nprecision", 0.30, 0.73, 0.75), ("Correctness\nkappa", 0.25, 0.55, 0.60),
            ("Paraphrase\nhit rate", 0.894, 0.869, 0.80), ("Decoy false match\n(lower is better)", 0.106, 0.062, None)]
    if SHRINK != 1.0:   # poster: short labels for a half-width slot
        rows = [(n, *r) for n, (_, *r) in zip(("Match\nprecision", "Correct.\nkappa", "Para-\nphrase hit",
                                               "Decoy match\n(lower=better)"), rows)]
    V6 = "#b3b3b3"
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.36
    for k, (name, v6, v7, bar) in enumerate(rows):
        for dx, v, col in ((-w / 2, v6, V6), (w / 2, v7, V7)):
            ax.bar(k + dx, v, w - 0.02, color=col, zorder=2)
            inside = v > 0.2   # inside labels sit mid-bar, clear of the dashed pre-set bars
            ax.text(k + dx, v / 2 if inside else v + 0.015, f"{v:.2f}", ha="center",
                    va="center" if inside else "bottom", fontsize=9, color="white" if inside else INK, zorder=5)
        if bar is not None:
            ax.plot([k - w - 0.04, k + w + 0.04], [bar, bar], color=INK, lw=1.2, ls="--", zorder=4)
            ax.text(k + w + 0.06, bar, f"{bar:.2f}", va="center", ha="left", fontsize=8, color=INK2)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(0, 1.0)
    ax.legend(handles=[Patch(color=V6, label="judge v6"), Patch(color=V7, label="judge v7"),
                       Line2D([], [], color=INK, lw=1.2, ls="--", label="bar set in advance")],
              frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    ax.set_title("LLM judge validation on dev (reference: blind LLM annotators; v7 on a held-out set)",
                 loc="left", fontsize=11, pad=26)
    save(fig, out, "judge_validation")


def overlap(a: str, b: str) -> float:
    """Of the human comments caught by either run, the share caught by both (judge v7)."""
    def caught(run):
        return {(r["task_id"], c) for r in map(json.loads, open(f"results/{run}/matches_{JUDGE}.jsonl"))
                for c, s in r["consolidated"]["humans"].items() if s == "CAUGHT"}
    x, y = caught(a), caught(b)
    return len(x & y) / len(x | y)


def fig_noise(out):
    """Dev only: two runs of A (same config, fresh samples) vs. runs of different conditions."""
    runs = {"A": "dev_A_deepseek", "A′": "dev_A_r1_deepseek", "B": "dev_B_deepseek", "C": "dev_C_deepseek"}
    if not Path(f"results/{runs['A′']}/matches_{JUDGE}.jsonl").exists():
        return
    pairs = [("A", "A′"), ("A", "C"), ("A′", "C"), ("A", "B"), ("A′", "B"), ("B", "C")]
    vals = [overlap(runs[a], runs[b]) for a, b in pairs]
    cols = [INK if (a, b) == ("A", "A′") else COLOR["C"] if "C" in (a, b) and "B" not in (a, b)
            else COLOR["B"] for a, b in pairs]
    labels = ["A vs A (rerun)" if (a, b) == ("A", "A′") else f"{a} vs {b}" for a, b in pairs]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ys = list(range(len(pairs)))[::-1]
    ax.barh(ys, vals, 0.62, color=cols, zorder=2)
    for y, v, col in zip(ys, vals, cols):   # value inside the bar end, clear of the floor line
        ax.text(v - 0.008, y, f"{v:.2f}", va="center", ha="right", fontsize=10,
                color=INK if col == COLOR["B"] else "white", fontweight="bold")
    ax.axvline(vals[0], color=INK, lw=1.2, ls="--", zorder=3)
    ax.text(vals[0] + 0.01, -0.45, "noise floor", fontsize=9, color=INK2, va="bottom")
    ax.set_yticks(ys, labels)
    ax.set_ylabel("Pair of runs compared")
    ax.set_xlim(0, 0.6)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Overlap (caught by both / caught by either)" if SHRINK != 1.0
                  else "Overlap of caught human comments (caught by both / caught by either)")
    ax.set_title("Run-to-run agreement on which comments are caught (dev, 24 PRs; A′ = A rerun)",
                 loc="left", fontsize=11)
    save(fig, out, "noise_floor")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--poster", action="store_true", help="Northeastern palette, large text, 400 dpi")
    args = ap.parse_args()
    global COLOR, V7, SHRINK
    if args.poster:
        COLOR, V7, SHRINK = NEU, NEU["C"], 0.72
        plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 12, "savefig.dpi": 400})
    if args.split == "test" and not args.allow_test:
        sys.exit("Refusing to read TEST results without --allow-test (invariant 2).")
    out = Path("figures") / args.split / ("poster" if args.poster else "")
    out.mkdir(parents=True, exist_ok=True)
    R = load(args.split)
    fig_by_type(R, out, args.split)
    fig_overall(R, out, args.split)
    fig_cost(R, out, args.split)
    fig_judge(out)
    fig_noise(out)
    for c in CONDS:
        print(f"{c}: cost/PR ${R[c]['cost_per_pr']:.4f}, bundle {R[c]['tokens']:.0f} tok")
    print(f"-> {out}/")


if __name__ == "__main__":
    main()
