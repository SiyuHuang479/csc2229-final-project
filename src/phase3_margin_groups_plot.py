"""Presentation figure (run from the repo root: python src/phase3_margin_groups_plot.py).

Failure probability by normalized-margin group, one line per noise strength,
with sigma = 0.02 highlighted. Data: results/phase3_analysis/normalized_margin_bins.csv
(Phase 3, SciFact, k=10, single-relevant clean-success queries)."""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/phase3_analysis/normalized_margin_bins.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "plots/phase3/failure_by_margin_group_sigma_highlight.png"
rows = list(csv.DictReader(open(src)))
sigmas = ["0.005", "0.01", "0.02", "0.03", "0.05"]
HL = "0.02"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22})
fig, ax = plt.subplots(figsize=(14, 10), dpi=100)
x = [1, 2, 3, 4, 5]


def series(s):
    r = sorted((x for x in rows if x["sigma"] == s), key=lambda r: int(r["margin_bin"]))
    return [float(v["mean_p_fail_empirical"]) * 100 for v in r]


# Context lines first, highlight last so it sits on top.
for s in [s for s in sigmas if s != HL] + [HL]:
    ys = series(s)
    hl = s == HL
    ax.plot(x, ys, color="#B5561C" if hl else "#BDB6AA", linewidth=5 if hl else 2.5,
            marker="o", markersize=13 if hl else 8, markeredgecolor="white",
            markeredgewidth=2, zorder=4 if hl else 2)
    ax.annotate(f"σ = {s}", xy=(1, ys[0]), xytext=(-16, 0), textcoords="offset points",
                ha="right", va="center", fontsize=23 if hl else 20,
                color="#14213D" if hl else "#7A7F88", fontweight="bold" if hl else "normal")

hl = series(HL)
ax.annotate(f"{hl[0]:.0f}%", xy=(1, hl[0]), xytext=(0, 24), textcoords="offset points",
            ha="center", va="bottom", fontsize=26, fontweight="bold", color="#B5561C")
ax.annotate(f"{hl[4]:.0f}%", xy=(5, hl[4]), xytext=(20, 0), textcoords="offset points",
            ha="left", va="center", fontsize=26, fontweight="bold", color="#B5561C")

ax.annotate("Noise strength", xy=(1, 93), xytext=(-16, 0), textcoords="offset points",
            ha="right", va="center", fontsize=20, color="#4A5568", fontweight="bold")
ax.set_xlim(-0.15, 5.6)
ax.set_ylim(-3, 100)
ax.set_xticks(x)
ax.set_xticklabels(["1\nsmallest\nmargin", "2", "3", "4", "5\nlargest\nmargin"])
ax.set_ylabel("Failure probability (%)", fontsize=24, color="#14213D")
ax.set_xlabel("Query group (by normalized margin)", fontsize=24, color="#14213D", labelpad=12)
ax.yaxis.grid(True, color="#E4E0D8", linewidth=1)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#9AA0A8")
ax.tick_params(colors="#4A5568", length=0, pad=8)
fig.tight_layout()
fig.savefig(out, dpi=100, facecolor="white")
print("saved", out)
