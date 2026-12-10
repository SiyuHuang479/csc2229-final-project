"""Presentation figure (run from the repo root: python src/phase5_model_comparison_plot.py).

Which measurement predicts failure? (Phase 5, SciFact, k=10, single-relevant queries).

Score = share of the full model's improvement over a no-information guess
(predicting the average failure rate for every query), from out-of-fold log-loss:
    (baseline - model) / (baseline - full) * 100
Point values use density c = 2; the density bar also shows its range over c = 1, 2, 3.
Input: results/phase5/model_comparison.csv
"""
import csv
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/phase5/model_comparison.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "plots/phase5/model_comparison_share.png"
rows = list(csv.DictReader(open(src)))


def scores(c):
    sel = {r["model"]: r for r in rows if r["cohort"] == "single_relevant" and r["density_c"] == c}
    p = float(sel["theory"]["mean_p_fail"])
    base = -(p * math.log(p) + (1 - p) * math.log(1 - p))
    full = float(sel["margin_density_sigma"]["logloss_per_trial"])
    return {m: (base - float(r["logloss_per_trial"])) / (base - full) * 100 for m, r in sel.items()}


s2 = scores("2")
dens_range = [scores(c)["density"] for c in ("1", "2", "3")]

items = [
    ("Boundary theory\n(formula, no training)", s2["theory"], False),
    ("Density only", s2["density"], False),
    ("Normalized margin only", s2["margin"], True),
    ("Margin + noise strength", s2["margin_sigma"], False),
    ("All three (full model)", 100.0, False),
]

INK, BODY, ACC, GREY = "#14213D", "#4A5568", "#B5561C", "#C9C2B6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22})
fig, ax = plt.subplots(figsize=(14, 10), dpi=100)
ys = list(range(len(items)))[::-1]
for y, (label, v, hl) in zip(ys, items):
    ax.barh(y, v, height=0.56, color=ACC if hl else GREY, zorder=2)
    ax.text(v + 1.2, y, f"{v:.0f}%", va="center", ha="left", fontsize=24,
            fontweight="bold" if hl else "normal", color=ACC if hl else INK)
# Density's range over c = 1, 2, 3 goes in its axis label, away from the bars.
lo, hi = min(dens_range), max(dens_range)
items[1] = (f"Density only\n({lo:.0f}–{hi:.0f}%, depends on\nhow density is defined)", items[1][1], False)

ax.set_yticks(ys)
ax.set_yticklabels([i[0] for i in items], fontsize=22, color=INK)
for t, (_, _, hl) in zip(ax.get_yticklabels(), items):
    if hl:
        t.set_fontweight("bold")
ax.set_xlim(0, 112)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0%\n(guessing the\naverage)", "25%", "50%", "75%", "100%\n(full model)"])
ax.xaxis.grid(True, color="#E4E0D8", linewidth=1)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#9AA0A8")
ax.tick_params(colors=BODY, length=0, pad=10)
fig.tight_layout()
fig.savefig(out, dpi=100, facecolor="white")
print("saved", out)
for label, v, _ in items:
    print(f"{label!r}: {v:.1f}")
print("density range", [round(d, 1) for d in dens_range])
