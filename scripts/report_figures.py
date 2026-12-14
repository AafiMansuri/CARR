"""Figures for the M3 report, sized for the NeurIPS column so text comes out at one size. Free.

  uv run python scripts/report_figures.py --allow-test

  architecture    pipeline (context step -> 3 parallel specialists -> consolidate -> critique)
                  with condition C's explore-then-select subgraph
  recall_by_type  test recall per difficulty type with 95% CIs        (report copy of make_figures.py)
  cost            test cost per PR, split into C's exploration and the review itself
  noise_floor     dev overlap of caught comments between pairs of runs (report copy of make_figures.py)
  loss_stages     where each catchable human comment was lost, per setup (test A/B/C, dev A/O),
                  from results/taxonomy/summary.json (scripts/comment_taxonomy.py analyse)

The half-width figures share one height (FIG_H) and font size, and the .tex includes them at the
same height, so their text renders at the same size. No titles: the captions carry them.
Writes figures/report/*.{pdf,png} (committed, used by the README) and copies the PDFs into
report/figures/ for the LaTeX source when that local folder exists.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path("figures/report")
TEX = Path("report/figures")   # local LaTeX source (gitignored)
JUDGE = "judge-v7"
INK, MUTED, LINE, GRID = "#1f2328", "#59636e", "#8c959f", "#e6e6e6"
COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
NAMES = {"A": "A: diff only", "B": "B: static", "C": "C: agent"}
TYPES = {"Type1_Direct": "Type 1\n(in diff)", "Type2_Contextual": "Type 2\n(same file)",
         "Type3_Latent_Candidate": "Type 3\n(other files)"}
FIG_H = 2.3   # inches; half-width figures
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.fontsize": 7.5})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- architecture
def box(ax, x, y, w, h, text, fc="#ffffff", ec=LINE, bold=False, size=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.2)


def arrow(ax, p, q, ls="-", color=MUTED):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=1, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def architecture() -> None:
    # Coordinates are in inches (axes span the figure 1:1), so font sizes and box sizes compare
    # directly: a 7.5pt line is ~0.1 in tall and ~0.055 in per character.
    W, H = 7.35, 3.62
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.grid(False)
    yc = 2.72                                   # centre line of the main pipeline
    box(ax, 0.05, yc - 0.33, 0.95, 0.66, "Pull request\n(title, desc.,\nfull diff)", size=7)
    # context step
    ax.add_patch(FancyBboxPatch((1.25, yc - 0.62), 1.45, 1.42, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#fff4e5", ec="#d4a056", lw=1.1, ls="--"))
    ax.text(1.975, yc + 0.66, "Context step\n(only this varies)", ha="center", va="center",
            fontsize=6.8, color="#8a5a00", linespacing=1.1)
    for k, (t, fc, ec) in enumerate([("A: diff only", "#ffffff", LINE), ("B: static rules", "#ffffff", LINE),
                                     ("C: agent", "#e8f1fb", "#5b8fd0")]):
        box(ax, 1.37, yc + 0.18 - k * 0.36, 1.21, 0.28, t, fc=fc, ec=ec, size=7)
    arrow(ax, (1.0, yc), (1.25, yc))
    # specialists
    for k, name in enumerate(["Correctness", "Integration", "Maintainability"]):
        y = yc + 0.42 - k * 0.42
        box(ax, 3.05, y - 0.17, 1.1, 0.34, name, size=7)
        arrow(ax, (2.7, yc), (3.05, y))
        arrow(ax, (4.15, y), (4.45, yc))
    ax.text(3.6, yc - 0.82, "3 specialist reviewers\n(parallel fan-out / fan-in)", ha="center",
            va="center", fontsize=6.5, color=MUTED, linespacing=1.1)
    box(ax, 4.45, yc - 0.28, 0.85, 0.56, "Consolidate\n(merge by id)", size=7)
    box(ax, 5.5, yc - 0.28, 0.75, 0.56, "Critique\n(drop only)", size=7)
    box(ax, 6.45, yc - 0.28, 0.85, 0.56, "Review\n(~13 issues)", bold=True, size=6.8)
    arrow(ax, (5.3, yc), (5.5, yc)); arrow(ax, (6.25, yc), (6.45, yc))
    box(ax, 6.05, yc - 1.12, 1.25, 0.5, "LLM judge vs.\nhuman comments", fc="#f6f8fa", size=6.8)
    arrow(ax, (6.875, yc - 0.28), (6.875, yc - 0.62), ls="--")
    # C subgraph
    ax.add_patch(FancyBboxPatch((0.05, 0.05), 5.65, 1.4, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#f3f8fe", ec="#5b8fd0", lw=1))
    ax.text(0.17, 1.3, "Setup C subgraph: explore, then select", fontsize=7.3, color="#1d4f91",
            fontweight="bold", va="center")
    yb = 0.66
    box(ax, 0.17, yb - 0.25, 0.75, 0.5, "PR + diff", size=7)
    box(ax, 1.17, yb - 0.3, 1.0, 0.6, "agent\n(LLM picks\ntool calls)", size=7)
    box(ax, 2.8, yb - 0.42, 1.45, 0.84,
        "read-only tools:\noutline, find_callers,\nfind_definition,\nsearch_code, read_file,\nlist_dir, finish",
        size=6.3)
    box(ax, 4.55, yb - 0.3, 1.02, 0.6, "select\n(rank picks,\n≤ 6k tokens)", size=7)
    arrow(ax, (0.92, yb), (1.17, yb))
    arrow(ax, (2.17, yb + 0.12), (2.85, yb + 0.12)); arrow(ax, (2.85, yb - 0.12), (2.17, yb - 0.12))
    ax.text(2.51, yb + 0.2, "calls", ha="center", fontsize=6.3, color=MUTED)
    ax.text(2.51, yb - 0.31, "results", ha="center", fontsize=6.3, color=MUTED)
    arrow(ax, (4.2, yb), (4.55, yb))
    ax.text(4.375, yb + 0.43, "finish or\n10 turns", ha="center", fontsize=6.0, color=MUTED,
            linespacing=1.05)
    ax.text(5.6, 0.12, "code enforces: no diff lines, budget", ha="right", fontsize=6.0, color=MUTED)
    arrow(ax, (1.975, yc - 0.62), (1.975, 1.45), ls=":", color="#5b8fd0")
    save(fig, "architecture")


# ---------------------------------------------------------------- results figures
def load(split):
    out = {}
    for c in "ABC":
        d = Path("results") / f"{split}_{c}_deepseek"
        m = json.loads((d / f"metrics_{JUDGE}.json").read_text())
        assert m["judge_version"] == "v7", f"{d} not judged with v7"
        reviews = [json.loads(l) for l in open(d / "reviews.jsonl")]
        seen, cost = set(), 0.0
        for l in open(d / "llm_calls.jsonl"):
            r = json.loads(l)
            if r["key"] not in seen:      # each distinct call once (cached replays repeat it)
                seen.add(r["key"]); cost += r["cost_usd"]
        retr = sum(r["bundle"].get("retrieval", {}).get("cost_usd", 0) for r in reviews)
        out[c] = {"m": m["consolidated"], "cost": cost / len(reviews), "retrieval": retr / len(reviews)}
    return out


def recall_by_type(R) -> None:
    fig, ax = plt.subplots(figsize=(3.6, FIG_H))
    w = 0.26
    for k, c in enumerate("ABC"):
        rb = R[c]["m"]["recall_by_type"]
        xs = [i + (k - 1) * w for i in range(3)]
        v = [rb[t]["value"] for t in TYPES]
        lo = [x - rb[t]["ci"][0] for x, t in zip(v, TYPES)]
        hi = [rb[t]["ci"][1] - x for x, t in zip(v, TYPES)]
        ax.bar(xs, v, w - 0.03, color=COLOR[c], label=NAMES[c], zorder=2)
        ax.errorbar(xs, v, yerr=[lo, hi], fmt="none", ecolor=MUTED, elinewidth=0.9, capsize=2, zorder=3)
    n = R["A"]["m"]["recall_by_type"]
    ax.set_xticks(range(3), [f"{TYPES[t]}\nn={n[t]['n']}" for t in TYPES])
    ax.set_ylabel("Recall of human comments")
    ax.set_ylim(0, 0.25)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.13),
              handlelength=1, columnspacing=1)
    save(fig, "recall_by_type")


def cost(R) -> None:
    fig, ax = plt.subplots(figsize=(2.4, FIG_H))
    for k, c in enumerate("ABC"):
        retr, total = R[c]["retrieval"], R[c]["cost"]
        ax.bar(k, total - retr, 0.6, color=COLOR[c], zorder=2)
        if retr:
            ax.bar(k, retr, 0.6, bottom=total - retr, color=COLOR[c], alpha=0.45, hatch="////",
                   edgecolor="white", lw=0, zorder=2)
            ax.text(k + 0.36, total - retr / 2, "exploration", ha="left", va="center", fontsize=7,
                    color=MUTED)
            ax.text(k + 0.36, (total - retr) / 2, "review", ha="left", va="center", fontsize=7,
                    color=MUTED)
        ax.text(k, total + 0.001, f"${total:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(3), ["A", "B", "C"])
    ax.set_ylabel("Reviewer cost per PR (USD)")
    ax.set_ylim(0, 0.052); ax.set_xlim(-0.5, 3.3)
    save(fig, "cost")


def noise_floor() -> None:
    runs = {"A": "dev_A_deepseek", "A′": "dev_A_r1_deepseek", "B": "dev_B_deepseek", "C": "dev_C_deepseek"}

    def caught(run):
        return {(r["task_id"], c) for r in map(json.loads, open(f"results/{run}/matches_{JUDGE}.jsonl"))
                for c, s in r["consolidated"]["humans"].items() if s == "CAUGHT"}
    pairs = [("A", "A′"), ("A", "C"), ("A′", "C"), ("A", "B"), ("A′", "B"), ("B", "C")]
    vals = []
    for a, b in pairs:
        x, y = caught(runs[a]), caught(runs[b]); vals.append(len(x & y) / len(x | y))
    cols = [INK if (a, b) == ("A", "A′") else LINE for a, b in pairs]
    labels = ["A vs A′ (rerun)" if (a, b) == ("A", "A′") else f"{a} vs {b}" for a, b in pairs]
    fig, ax = plt.subplots(figsize=(3.0, FIG_H))
    ys = list(range(len(pairs)))[::-1]
    ax.barh(ys, vals, 0.62, color=cols, zorder=2)
    for y, v in zip(ys, vals):
        ax.text(v + 0.008, y, f"{v:.2f}", va="center", ha="left", fontsize=7.5)
    ax.axvline(vals[0], color=INK, lw=0.9, ls="--", zorder=3)
    ax.text(vals[0] + 0.01, ys[0] + 0.55, "noise floor", fontsize=7, color=MUTED, va="center")
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, 0.55); ax.set_ylim(-0.6, len(pairs) - 0.1)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("Overlap of caught comments\n(caught by both / caught by either)")
    save(fig, "noise_floor")


STAGES = [  # (label, keys in summary.json, colour)
    ("caught", ["caught"], "#1a7f37"),
    ("same topic, different fix", ["verifier: different change"], "#bf8700"),
    ("same place, different topic", ["not shortlisted (different topic)"], "#e0a23b"),
    ("merged away / dropped by critique", ["merged away", "dropped by critique"], "#8c959f"),
    ("no AI issue within 10 lines", ["no nearby issue"], "#d0d7de"),
]


def loss_stages() -> None:
    s = json.load(open("results/taxonomy/summary.json"))
    rows = [("Test A", s["test"]["A"]), ("Test B", s["test"]["B"]), ("Test C", s["test"]["C"]),
            ("Dev A", s["dev"]["A"]), ("Dev O (oracle)", s["dev"]["O"])]
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    ax.grid(False)
    for y, (name, m) in enumerate(rows):
        st = m["catchable_comments_by_stage"]; n = sum(st.values()); left = 0
        for label, keys, col in STAGES:
            v = sum(st.get(k, 0) for k in keys) / n
            ax.barh(y, v, left=left, color=col, edgecolor="white", lw=1.2, height=0.7,
                    label=label if y == 0 else None)
            if v >= 0.07:
                ax.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if col in ("#1a7f37", "#bf8700") else INK)
            left += v
        ax.text(1.01, y, f"n={n}", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of catchable human comments")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=3, frameon=False)
    save(fig, "loss_stages")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true")
    if not ap.parse_args().allow_test:
        sys.exit("Uses TEST outputs: pass --allow-test (invariant 2; analysis only).")
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    R = load("test")
    recall_by_type(R)
    cost(R)
    noise_floor()
    loss_stages()
    if TEX.parent.exists():
        TEX.mkdir(exist_ok=True)
        for f in OUT.glob("*.pdf"):
            (TEX / f.name).write_bytes(f.read_bytes())
    for c in "ABC":
        print(f"{c}: cost/PR ${R[c]['cost']:.4f} (exploration ${R[c]['retrieval']:.4f})")
    print(f"wrote {OUT}/{{architecture,recall_by_type,cost,noise_floor,loss_stages}}.pdf")


if __name__ == "__main__":
    main()
