"""Presentation figure (run from the repo root: python src/phase6_relevance_bars_plot.py).

Failure at sigma = 0.05 (k = 10) by number of relevant documents per query, per dataset.

Input: results/phase6/relevance_redundancy.csv
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/phase6/relevance_redundancy.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "plots/phase6/failure_by_relevant_docs.png"
rows = [r for r in csv.DictReader(open(src)) if r["k"] == "10" and r["sigma"] == "0.05"]

buckets = ["1", "2-5", "6-10", ">10"]
blabels = ["1", "2–5", "6–10", "more than 10"]
datasets = [("scifact", "SciFact", "#14213D"), ("nfcorpus", "NFCorpus", "#B5561C"), ("fiqa", "FiQA", "#2F6FB0")]
INK, BODY, GREY = "#14213D", "#4A5568", "#9AA0A8"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22})
fig, ax = plt.subplots(figsize=(14, 10), dpi=100)
W = 0.26
for j, (key, name, color) in enumerate(datasets):
    for i, b in enumerate(buckets):
        r = next((r for r in rows if r["dataset"] == key and r["relevance_bucket"] == b), None)
        x = i + (j - 1) * (W + 0.02)
        if r is None:
            continue
        v, n = float(r["mean_p_fail"]) * 100, int(r["n_queries"])
        small = n < 20
        ax.bar(x, v, width=W, color=color, alpha=0.4 if small else 1.0, zorder=2)
        ax.text(x, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=19,
                color=INK, fontweight="bold" if not small else "normal")
        ax.text(x, -1.8, f"n={n}", ha="center", va="top", fontsize=17, color=BODY if not small else GREY)
    ax.bar(0, 0, color=color, label=name)

ax.set_xticks(range(len(buckets)))
ax.set_xticklabels(blabels, fontsize=22, color=INK)
ax.tick_params(axis="x", pad=52, length=0)
ax.set_xlabel("Relevant documents per query", fontsize=24, color=INK, labelpad=10)
ax.set_ylabel("Failure probability at σ = 0.05 (%)", fontsize=24, color=INK)
ax.set_ylim(0, 65)
ax.set_xlim(-0.6, 3.6)
ax.yaxis.grid(True, color="#E4E0D8", linewidth=1)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(GREY)
ax.tick_params(axis="y", colors=BODY, length=0, pad=8)
ax.legend(loc="upper right", frameon=False, fontsize=22)
ax.text(3.55, 46, "Faded bars: fewer than 20 queries", ha="right", va="top", fontsize=17, color=BODY)
fig.tight_layout()
fig.savefig(out, dpi=100, facecolor="white")
print("saved", out)
