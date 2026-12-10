"""Presentation figure (run from the repo root: python src/phase4_tradeoff_annotated_plot.py).

Annotated privacy-utility trade-off (Phase 4, SciFact).

x = search success (Hit@10), y = Vec2Text Token F1 (attacker recovery).
Inputs: results/phase4/tradeoff/privacy_utility_summary.csv (sigma > 0)
        results/phase4/vec2text/metrics_by_sigma.csv (sigma = 0 F1)
        results/scifact_clean_metrics_gtr_st.json (clean Hit@10)
"""
import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

root = sys.argv[1] if len(sys.argv) > 1 else "."
out = sys.argv[2] if len(sys.argv) > 2 else "plots/phase4/privacy_utility_tradeoff_annotated.png"

rows = list(csv.DictReader(open(f"{root}/results/phase4/tradeoff/privacy_utility_summary.csv")))
v2t = {r["sigma"]: r for r in csv.DictReader(open(f"{root}/results/phase4/vec2text/metrics_by_sigma.csv"))}
clean = json.load(open(f"{root}/results/scifact_clean_metrics_gtr_st.json"))

pts = [(0.0, clean["hit_at_10"], float(v2t["0.0"]["mean_token_f1"]))]
pts += [(float(r["sigma"]), float(r["mean_hit_at_10"]), float(r["mean_token_f1"])) for r in rows]

INK, BODY, ACC, GREY = "#14213D", "#4A5568", "#B5561C", "#9AA0A8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22})
fig, ax = plt.subplots(figsize=(14, 10), dpi=100)

# Sweet-spot band behind the points (sigma 0.015-0.025).
sweet = [p for p in pts if 0.015 <= p[0] <= 0.025]
x0, x1 = min(p[1] for p in sweet) - 0.015, max(p[1] for p in sweet) + 0.015
y0, y1 = min(p[2] for p in sweet) - 0.008, max(p[2] for p in sweet) + 0.008
ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.006",
                            facecolor="#F8E6D8", edgecolor=ACC, linewidth=2, zorder=1,
                            mutation_aspect=(0.17 / 0.4)))
ax.text((x0 + x1) / 2, y0 - 0.006, "Sweet spot\nσ ≈ 0.015–0.025", ha="center", va="top",
        fontsize=22, fontweight="bold", color=ACC)

xs = [p[1] for p in pts]
ys = [p[2] for p in pts]
ax.plot(xs, ys, color=INK, linewidth=3, zorder=2)
for s, x, y in pts:
    in_sweet = 0.015 <= s <= 0.025
    ax.scatter([x], [y], s=170 if in_sweet else 120, color=ACC if in_sweet else INK,
               edgecolor="white", linewidth=2, zorder=3)

labels = {0.0: ("no noise", (12, 10), "left"), 0.01: ("σ = 0.01", (14, 0), "left"),
          0.03: ("σ = 0.03", (-12, -26), "right"), 0.05: ("σ = 0.05", (0, 22), "center")}
for s, x, y in pts:
    if s in labels:
        text, off, ha = labels[s]
        ax.annotate(text, xy=(x, y), xytext=off, textcoords="offset points", ha=ha,
                    va="center", fontsize=20, color=BODY)

# Phase arrows.
ax.add_patch(FancyArrowPatch((0.688, 0.152), (0.688, 0.100), arrowstyle="-|>", mutation_scale=30,
                             linewidth=3, color=ACC, zorder=2))
ax.text(0.676, 0.126, "Cheap privacy:\nattacker recovers\nmuch less, search\nbarely drops", ha="right",
        va="center", fontsize=20, color=INK)
ax.add_patch(FancyArrowPatch((0.60, 0.040), (0.44, 0.040), arrowstyle="-|>", mutation_scale=30,
                             linewidth=3, color=GREY, zorder=2))
ax.text(0.52, 0.033, "Only costs search: no extra privacy", ha="center", va="top",
        fontsize=20, color=BODY)

ax.set_xlim(0.40, 0.80)
ax.set_ylim(0.020, 0.165)
ax.set_xlabel("Search success, Hit@10  (right = better)", fontsize=24, color=INK, labelpad=12)
ax.set_ylabel("Text recovered by attacker (Token F1)", fontsize=24, color=INK)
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
