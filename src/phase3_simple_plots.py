"""
Simple Phase 3 plotting script.

Purpose
-------
This script is intentionally lightweight:
- it does NOT write narrative conclusions
- it does NOT generate automatic markdown analysis
- it only produces useful sigma-based curves and a few helper summary tables

Inputs
------
results/scifact_query_geometry.csv
results/scifact_noise_query.csv
results/scifact_noise_metrics.csv
results/scifact_clean_metrics_gtr_st.json   (optional)

Outputs
-------
plots/phase3_simple/
    hit_at_10_vs_sigma.png
    ndcg_at_10_vs_sigma.png
    fail_clean_cohort_at_10_vs_sigma.png
    theory_vs_empirical_mean_all_clean.png
    theory_vs_empirical_mean_single_relevant.png
    theory_error_vs_sigma_all_clean.png
    theory_error_vs_sigma_single_relevant.png
    density_vs_sigma_single_relevant.png
    single_vs_multi_empirical_failure.png

results/phase3_simple/
    merged_phase3_for_plotting.csv
    sigma_summary_all_clean.csv
    sigma_summary_single_relevant.csv
    sigma_summary_multi_relevant.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Basic config
# ============================================================

K = 10

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

GEOMETRY_PATH = RESULTS_DIR / "scifact_query_geometry.csv"
NOISE_QUERY_PATH = RESULTS_DIR / "scifact_noise_query.csv"
NOISE_METRICS_PATH = RESULTS_DIR / "scifact_noise_metrics.csv"
CLEAN_METRICS_PATH = RESULTS_DIR / "scifact_clean_metrics_gtr_st.json"

OUT_RESULTS_DIR = RESULTS_DIR / "phase3_simple"
OUT_PLOTS_DIR = PROJECT_ROOT / "plots" / "phase3_simple"

OUT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Load data
# ============================================================

geometry = pd.read_csv(GEOMETRY_PATH, dtype={"query_id": str})
noise_query = pd.read_csv(NOISE_QUERY_PATH, dtype={"query_id": str})
noise_metrics = pd.read_csv(NOISE_METRICS_PATH)

geometry["sigma_key"] = geometry["sigma"].round(8)
noise_query["sigma_key"] = noise_query["sigma"].round(8)

merged = geometry.merge(
    noise_query.drop(columns=["sigma"]),
    on=["query_id", "sigma_key"],
    how="inner",
    validate="one_to_one",
    suffixes=("_geometry", "_noise"),
)

# The noise-side sigma column was dropped before the merge, so the
# geometry-side sigma keeps its original name: "sigma".
#
# Do NOT look for "sigma_geometry" here.
if "sigma" not in merged.columns:
    raise KeyError(
        "Expected canonical 'sigma' column after merge, but it was not found."
    )

# Consistency checks + canonical columns
for col in [f"clean_success_at_{K}", "num_relevant_docs"]:
    a = f"{col}_geometry"
    b = f"{col}_noise"
    if a in merged.columns and b in merged.columns:
        if not (merged[a] == merged[b]).all():
            raise ValueError(f"Inconsistent values between geometry and noise files for {col}")
        merged[col] = merged[a]

merged["theory_residual"] = merged[f"p_fail_at_{K}"] - merged[f"p_boundary_{K}"]
merged["is_single_relevant"] = merged["num_relevant_docs"] == 1
merged["is_multi_relevant"] = merged["num_relevant_docs"] > 1

merged.to_csv(OUT_RESULTS_DIR / "merged_phase3_for_plotting.csv", index=False)


# ============================================================
# Cohorts
# ============================================================

all_clean = merged[merged[f"clean_success_at_{K}"] == 1].copy()
single_clean = all_clean[all_clean["is_single_relevant"]].copy()
multi_clean = all_clean[all_clean["is_multi_relevant"]].copy()


def make_sigma_summary(df: pd.DataFrame, cohort_name: str) -> pd.DataFrame:
    summary = (
        df.groupby("sigma", as_index=False)
        .agg(
            num_rows=("query_id", "size"),
            num_queries=("query_id", "nunique"),
            mean_p_boundary=(f"p_boundary_{K}", "mean"),
            mean_p_fail_empirical=(f"p_fail_at_{K}", "mean"),
            mean_theory_residual=("theory_residual", "mean"),
            mean_density_c2=("density_c2", "mean"),
            mean_hit_at_10=("mean_hit_at_10", "mean"),
            mean_ndcg_at_10=("mean_ndcg_at_10", "mean"),
            mean_recall_at_10=("mean_recall_at_10", "mean"),
        )
    )
    summary["cohort"] = cohort_name
    return summary


summary_all = make_sigma_summary(all_clean, "all_clean_success")
summary_single = make_sigma_summary(single_clean, "single_relevant_clean_success")
summary_multi = make_sigma_summary(multi_clean, "multi_relevant_clean_success")

summary_all.to_csv(OUT_RESULTS_DIR / "sigma_summary_all_clean.csv", index=False)
summary_single.to_csv(OUT_RESULTS_DIR / "sigma_summary_single_relevant.csv", index=False)
summary_multi.to_csv(OUT_RESULTS_DIR / "sigma_summary_multi_relevant.csv", index=False)


# ============================================================
# Helper: save figure
# ============================================================

def save_fig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT_PLOTS_DIR / name, dpi=200, bbox_inches="tight")
    plt.close()


# ============================================================
# Plot 1: Hit@10 vs sigma
# ============================================================

plt.figure(figsize=(7, 5))

if CLEAN_METRICS_PATH.exists():
    with open(CLEAN_METRICS_PATH, "r", encoding="utf-8") as f:
        clean_metrics = json.load(f)

    xs = np.concatenate([[0.0], noise_metrics["sigma"].to_numpy()])
    ys = np.concatenate([[clean_metrics["hit_at_10"]], noise_metrics["mean_hit_at_10"].to_numpy()])
else:
    xs = noise_metrics["sigma"].to_numpy()
    ys = noise_metrics["mean_hit_at_10"].to_numpy()

plt.plot(xs, ys, marker="o")
plt.xlabel("Gaussian noise sigma")
plt.ylabel("Hit@10")
plt.title("Hit@10 vs sigma")
plt.grid(alpha=0.25)
save_fig("hit_at_10_vs_sigma.png")


# ============================================================
# Plot 2: NDCG@10 vs sigma
# ============================================================

plt.figure(figsize=(7, 5))

if CLEAN_METRICS_PATH.exists():
    xs = np.concatenate([[0.0], noise_metrics["sigma"].to_numpy()])
    ys = np.concatenate([[clean_metrics["ndcg_at_10"]], noise_metrics["mean_ndcg_at_10"].to_numpy()])
else:
    xs = noise_metrics["sigma"].to_numpy()
    ys = noise_metrics["mean_ndcg_at_10"].to_numpy()

plt.plot(xs, ys, marker="o")
plt.xlabel("Gaussian noise sigma")
plt.ylabel("NDCG@10")
plt.title("NDCG@10 vs sigma")
plt.grid(alpha=0.25)
save_fig("ndcg_at_10_vs_sigma.png")


# ============================================================
# Plot 3: empirical failure among clean cohort vs sigma
# ============================================================

plt.figure(figsize=(7, 5))
plt.plot(
    noise_metrics["sigma"],
    noise_metrics["mean_p_fail_clean_cohort_at_10"],
    marker="o",
)
plt.xlabel("Gaussian noise sigma")
plt.ylabel("Mean empirical P(fail@10)")
plt.title("Empirical Top-10 failure vs sigma (clean-success cohort)")
plt.grid(alpha=0.25)
save_fig("fail_clean_cohort_at_10_vs_sigma.png")


# ============================================================
# Plot 4: theory vs empirical mean failure vs sigma (all clean)
# ============================================================

plt.figure(figsize=(7, 5))
plt.plot(summary_all["sigma"], summary_all["mean_p_boundary"], marker="o", label="Boundary theory")
plt.plot(summary_all["sigma"], summary_all["mean_p_fail_empirical"], marker="o", label="Empirical")
plt.xlabel("Gaussian noise sigma")
plt.ylabel("Mean P(fail@10)")
plt.title("Theory vs empirical failure vs sigma (all clean-success queries)")
plt.legend()
plt.grid(alpha=0.25)
save_fig("theory_vs_empirical_mean_all_clean.png")


# ============================================================
# Plot 5: theory vs empirical mean failure vs sigma (single relevant)
# ============================================================

plt.figure(figsize=(7, 5))
plt.plot(summary_single["sigma"], summary_single["mean_p_boundary"], marker="o", label="Boundary theory")
plt.plot(summary_single["sigma"], summary_single["mean_p_fail_empirical"], marker="o", label="Empirical")
plt.xlabel("Gaussian noise sigma")
plt.ylabel("Mean P(fail@10)")
plt.title("Theory vs empirical failure vs sigma (single-relevant clean-success queries)")
plt.legend()
plt.grid(alpha=0.25)
save_fig("theory_vs_empirical_mean_single_relevant.png")


# ============================================================
# Plot 6: theory error vs sigma (all clean)
# ============================================================

plt.figure(figsize=(7, 5))
plt.plot(summary_all["sigma"], summary_all["mean_theory_residual"], marker="o")
plt.axhline(0.0, linestyle="--")
plt.xlabel("Gaussian noise sigma")
plt.ylabel("Empirical - theory")
plt.title("Theory error vs sigma (all clean-success queries)")
plt.grid(alpha=0.25)
save_fig("theory_error_vs_sigma_all_clean.png")


# ============================================================
# Plot 7: theory error vs sigma (single relevant)
# ============================================================

plt.figure(figsize=(7, 5))
plt.plot(summary_single["sigma"], summary_single["mean_theory_residual"], marker="o")
plt.axhline(0.0, linestyle="--")
plt.xlabel("Gaussian noise sigma")
plt.ylabel("Empirical - theory")
plt.title("Theory error vs sigma (single-relevant clean-success queries)")
plt.grid(alpha=0.25)
save_fig("theory_error_vs_sigma_single_relevant.png")


# ============================================================
# Plot 8: density vs sigma (single relevant)
# ============================================================

plt.figure(figsize=(7, 5))
plt.plot(summary_single["sigma"], summary_single["mean_density_c2"], marker="o")
plt.xlabel("Gaussian noise sigma")
plt.ylabel("Mean density_c2")
plt.title("Mean local density vs sigma (single-relevant clean-success queries)")
plt.grid(alpha=0.25)
save_fig("density_vs_sigma_single_relevant.png")


# ============================================================
# Plot 9: single vs multi empirical failure
# ============================================================

plt.figure(figsize=(7, 5))
plt.plot(summary_single["sigma"], summary_single["mean_p_fail_empirical"], marker="o", label="single relevant")
plt.plot(summary_multi["sigma"], summary_multi["mean_p_fail_empirical"], marker="o", label="multiple relevant")
plt.xlabel("Gaussian noise sigma")
plt.ylabel("Mean empirical P(fail@10)")
plt.title("Empirical failure vs sigma: single vs multiple relevant")
plt.legend()
plt.grid(alpha=0.25)
save_fig("single_vs_multi_empirical_failure.png")


print("=" * 72)
print("PHASE 3 SIMPLE PLOTS COMPLETE")
print("=" * 72)
print("\nSaved plots to:")
print(OUT_PLOTS_DIR)
print("\nSaved summary tables to:")
print(OUT_RESULTS_DIR)
