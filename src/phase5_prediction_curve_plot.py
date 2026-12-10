"""Presentation figure (run from the repo root: python src/phase5_prediction_curve_plot.py).

Failure probability vs normalized margin: measured vs predicted (Phase 5, SciFact, k=10).

Bins all (query, sigma) rows by normalized margin and plots, per bin:
  dots   = measured failure probability (mean p_fail_at_10)
  line   = full model's out-of-fold prediction (pred_margin_density_sigma)
  dashed = boundary theory (pred_theory)
Input: results/phase5/analysis_table.csv
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/phase5/analysis_table.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "plots/phase5/failure_vs_normalized_margin_prediction.png"

rows = list(csv.DictReader(open(src)))
W, XMAX = 0.5, 6.0
edges = [i * W for i in range(int(XMAX / W) + 1)]
bins = []
for lo, hi in zip(edges[:-1], edges[1:]):
    b = [r for r in rows if lo <= float(r["normalized_margin_10"]) < hi]
    if not b:
        continue
    mean = lambda k: sum(float(r[k]) for r in b) / len(b) * 100
    bins.append(((lo + hi) / 2, mean("p_fail_at_10"), mean("pred_margin_density_sigma"),
                 mean("pred_theory"), len(b)))

INK, BODY, ACC, BLUE, GREY = "#14213D", "#4A5568", "#B5561C", "#2F6FB0", "#9AA0A8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22})
fig, ax = plt.subplots(figsize=(14, 10), dpi=100)

x = [b[0] for b in bins]
ax.plot(x, [b[3] for b in bins], color=GREY, linewidth=3, linestyle=(0, (6, 4)), zorder=2)
ax.plot(x, [b[2] for b in bins], color=BLUE, linewidth=4, zorder=3)
ax.scatter(x, [b[1] for b in bins], s=190, color=ACC, edgecolor="white", linewidth=2, zorder=4)

# Direct labels.
ax.annotate("Measured", xy=(x[0], bins[0][1]), xytext=(18, 6), textcoords="offset points",
            fontsize=22, fontweight="bold", color=ACC, va="bottom")
ax.annotate("Model prediction", xy=(x[2], bins[2][2]), xytext=(22, 14), textcoords="offset points",
            fontsize=22, fontweight="bold", color=BLUE, va="bottom")
ax.text(3.2, 22, "Dashed: boundary theory,\npredicts too low", fontsize=20, color=BODY,
        ha="left", va="center")

ax.set_xlim(0, XMAX)
ax.set_ylim(-3, 100)
ax.set_xlabel("Normalized margin (safety gap in units of noise)", fontsize=24, color=INK, labelpad=12)
ax.set_ylabel("Failure probability (%)", fontsize=24, color=INK)
ax.yaxis.grid(True, color="#E4E0D8", linewidth=1)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(GREY)
ax.tick_params(colors=BODY, length=0, pad=8)
fig.tight_layout()
fig.savefig(out, dpi=100, facecolor="white")
print("saved", out)
for b in bins:
    print(f"x={b[0]:.2f} measured={b[1]:.1f} model={b[2]:.1f} theory={b[3]:.1f} n={b[4]}")
