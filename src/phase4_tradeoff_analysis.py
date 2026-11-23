"""
Phase 4C: Privacy-utility trade-off synthesis.

This script merges:
1. Phase 3 retrieval utility
2. Phase 4B empirical Vec2Text privacy
3. Phase 4A formal DP accounting

by the shared Gaussian noise level sigma.

Inputs
------
results/scifact_noise_metrics.csv
results/phase4/vec2text/metrics_by_sigma.csv
results/phase4/dp/dp_accounting.csv
results/scifact_clean_metrics_gtr_st.json   (optional but expected)

Outputs
-------
results/phase4/tradeoff/privacy_utility_summary.csv

plots/phase4/
    utility_vs_sigma.png
    vec2text_privacy_vs_sigma.png
    epsilon_vs_sigma_tradeoff.png
    privacy_utility_tradeoff.png

Interpretation
--------------
Retrieval utility:
    higher Hit@10 / NDCG@10 is better.

Empirical privacy:
    lower Vec2Text Token F1 / Precision is better.

Formal privacy:
    lower epsilon is better.

The privacy-utility scatter uses:
    x = Hit@10        (right is better utility)
    y = Vec2Text F1  (down is better privacy)

Therefore, points closer to the bottom-right are more attractive operating
points for the empirical privacy-utility trade-off.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PHASE3_METRICS_PATH = (
    PROJECT_ROOT
    / "results"
    / "scifact_noise_metrics.csv"
)

VEC2TEXT_METRICS_PATH = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "vec2text"
    / "metrics_by_sigma.csv"
)

DP_PATH = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "dp"
    / "dp_accounting.csv"
)

CLEAN_METRICS_PATH = (
    PROJECT_ROOT
    / "results"
    / "scifact_clean_metrics_gtr_st.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "tradeoff"
)

PLOTS_DIR = (
    PROJECT_ROOT
    / "plots"
    / "phase4"
)


# ============================================================
# Helpers
# ============================================================

def require_columns(
    df: pd.DataFrame,
    columns: list[str],
    source_name: str,
) -> None:
    """Fail early if an expected column is missing."""

    missing = [
        col
        for col in columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: "
            + ", ".join(missing)
            + f"\nAvailable columns: {list(df.columns)}"
        )


def load_clean_retrieval_metrics() -> tuple[float, float]:
    """
    Load clean Hit@10 and NDCG@10 from the canonical Phase 1 metrics file.

    The script supports a few likely key spellings so it is robust to the
    existing JSON naming style.
    """

    if not CLEAN_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Missing clean metrics file:\n{CLEAN_METRICS_PATH}"
        )

    with CLEAN_METRICS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    def first_existing(
        keys: list[str],
    ) -> float:
        for key in keys:
            if key in data:
                return float(
                    data[key]
                )

        raise KeyError(
            f"Could not find any of {keys} in "
            f"{CLEAN_METRICS_PATH}.\n"
            f"Available keys: {list(data.keys())}"
        )

    clean_hit10 = first_existing(
        [
            "Hit@10",
            "hit@10",
            "hit_at_10",
            "hit_10",
        ]
    )

    clean_ndcg10 = first_existing(
        [
            "NDCG@10",
            "ndcg@10",
            "ndcg_at_10",
            "ndcg_10",
        ]
    )

    return (
        clean_hit10,
        clean_ndcg10,
    )


# ============================================================
# Main
# ============================================================

def main() -> None:

    print("=" * 72)
    print("PHASE 4C PRIVACY-UTILITY SYNTHESIS")
    print("=" * 72)

    # --------------------------------------------------------
    # Load Phase 3 retrieval utility
    # --------------------------------------------------------

    phase3 = pd.read_csv(
        PHASE3_METRICS_PATH
    )

    require_columns(
        phase3,
        [
            "sigma",
            "mean_hit_at_10",
            "mean_ndcg_at_10",
            "mean_p_fail_clean_cohort_at_10",
        ],
        "Phase 3 metrics",
    )

    phase3 = phase3[
        [
            "sigma",
            "mean_hit_at_10",
            "mean_ndcg_at_10",
            "mean_p_fail_clean_cohort_at_10",
        ]
    ].copy()

    # --------------------------------------------------------
    # Load Phase 4B empirical privacy
    # --------------------------------------------------------

    vec = pd.read_csv(
        VEC2TEXT_METRICS_PATH
    )

    require_columns(
        vec,
        [
            "sigma",
            "mean_token_precision",
            "mean_token_recall",
            "mean_token_f1",
            "mean_bleu",
            "mean_token_f1_retention",
        ],
        "Vec2Text metrics",
    )

    # Save the clean Vec2Text baseline before removing sigma=0.
    clean_vec_rows = vec[
        np.isclose(
            vec["sigma"],
            0.0,
        )
    ]

    if len(clean_vec_rows) != 1:
        raise ValueError(
            "Expected exactly one Vec2Text clean row at sigma=0."
        )

    clean_vec_f1 = float(
        clean_vec_rows.iloc[0][
            "mean_token_f1"
        ]
    )

    clean_vec_precision = float(
        clean_vec_rows.iloc[0][
            "mean_token_precision"
        ]
    )

    vec_noisy = vec[
        vec["sigma"] > 0
    ][
        [
            "sigma",
            "mean_token_precision",
            "mean_token_recall",
            "mean_token_f1",
            "mean_bleu",
            "mean_token_f1_retention",
        ]
    ].copy()

    # --------------------------------------------------------
    # Load Phase 4A formal DP
    # --------------------------------------------------------

    dp = pd.read_csv(
        DP_PATH
    )

    require_columns(
        dp,
        [
            "sigma",
            "epsilon",
            "delta",
            "sensitivity_over_sigma",
        ],
        "DP accounting",
    )

    dp = dp[
        [
            "sigma",
            "epsilon",
            "delta",
            "sensitivity_over_sigma",
        ]
    ].copy()

    # --------------------------------------------------------
    # Merge on sigma
    # --------------------------------------------------------

    merged = (
        phase3
        .merge(
            vec_noisy,
            on="sigma",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            dp,
            on="sigma",
            how="inner",
            validate="one_to_one",
        )
        .sort_values(
            "sigma"
        )
        .reset_index(
            drop=True
        )
    )

    expected_sigmas = sorted(
        set(
            phase3["sigma"].round(10)
        )
        & set(
            vec_noisy["sigma"].round(10)
        )
        & set(
            dp["sigma"].round(10)
        )
    )

    if len(merged) != len(
        expected_sigmas
    ):
        raise ValueError(
            "Sigma merge produced an unexpected number of rows."
        )

    # --------------------------------------------------------
    # Clean retrieval baseline
    # --------------------------------------------------------

    clean_hit10, clean_ndcg10 = (
        load_clean_retrieval_metrics()
    )

    # --------------------------------------------------------
    # Derived trade-off quantities
    # --------------------------------------------------------

    # Retrieval retention relative to clean Phase 1.
    merged[
        "hit10_retention"
    ] = (
        merged["mean_hit_at_10"]
        / clean_hit10
    )

    merged[
        "ndcg10_retention"
    ] = (
        merged["mean_ndcg_at_10"]
        / clean_ndcg10
    )

    # Aggregate Vec2Text reconstruction ratio using ratio of means.
    # This is deliberately kept separate from mean_token_f1_retention,
    # which is the mean of per-document paired ratios.
    merged[
        "aggregate_f1_ratio_to_clean"
    ] = (
        merged["mean_token_f1"]
        / clean_vec_f1
    )

    merged[
        "aggregate_f1_reduction"
    ] = (
        1.0
        - merged[
            "aggregate_f1_ratio_to_clean"
        ]
    )

    merged[
        "aggregate_precision_ratio_to_clean"
    ] = (
        merged["mean_token_precision"]
        / clean_vec_precision
    )

    merged[
        "aggregate_precision_reduction"
    ] = (
        1.0
        - merged[
            "aggregate_precision_ratio_to_clean"
        ]
    )

    # A simple descriptive quantity, NOT a formal optimization objective:
    # empirical privacy gain divided by utility loss.
    #
    # This is useful for inspection only. Do not call it an "optimality score".
    utility_loss = (
        1.0
        - merged["hit10_retention"]
    )

    merged[
        "f1_reduction_per_hit10_loss"
    ] = np.where(
        utility_loss > 0,
        merged[
            "aggregate_f1_reduction"
        ]
        / utility_loss,
        np.nan,
    )

    # --------------------------------------------------------
    # Save summary table
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "privacy_utility_summary.csv"
    )

    merged.to_csv(
        output_path,
        index=False,
    )

    # ========================================================
    # Plot 1: retrieval utility vs sigma
    # ========================================================

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        merged["sigma"],
        merged["mean_hit_at_10"],
        marker="o",
        label="Hit@10",
    )

    plt.plot(
        merged["sigma"],
        merged["mean_ndcg_at_10"],
        marker="o",
        label="NDCG@10",
    )

    plt.axhline(
        clean_hit10,
        linestyle="--",
        linewidth=1,
        label="Clean Hit@10",
    )

    plt.axhline(
        clean_ndcg10,
        linestyle=":",
        linewidth=1,
        label="Clean NDCG@10",
    )

    plt.xlabel(
        "Gaussian noise sigma"
    )

    plt.ylabel(
        "Retrieval metric"
    )

    plt.title(
        "Retrieval utility vs Gaussian noise"
    )

    plt.legend()

    plt.tight_layout()

    utility_plot_path = (
        PLOTS_DIR
        / "utility_vs_sigma.png"
    )

    plt.savefig(
        utility_plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # Plot 2: empirical Vec2Text privacy vs sigma
    # ========================================================

    # Include the clean point at sigma=0.
    vec_plot = vec.sort_values(
        "sigma"
    )

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        vec_plot["sigma"],
        vec_plot["mean_token_precision"],
        marker="o",
        label="Token Precision",
    )

    plt.plot(
        vec_plot["sigma"],
        vec_plot["mean_token_f1"],
        marker="o",
        label="Token F1",
    )

    plt.xlabel(
        "Gaussian noise sigma"
    )

    plt.ylabel(
        "Vec2Text reconstruction quality"
    )

    plt.title(
        "Embedding inversion quality vs Gaussian noise"
    )

    plt.legend()

    plt.tight_layout()

    vec_plot_path = (
        PLOTS_DIR
        / "vec2text_privacy_vs_sigma.png"
    )

    plt.savefig(
        vec_plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # Plot 3: formal epsilon vs sigma
    # ========================================================

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        merged["sigma"],
        merged["epsilon"],
        marker="o",
    )

    plt.yscale(
        "log"
    )

    plt.xlabel(
        "Gaussian noise sigma"
    )

    plt.ylabel(
        "epsilon (log scale)"
    )

    plt.title(
        "Worst-case formal DP guarantee"
    )

    plt.tight_layout()

    epsilon_plot_path = (
        PLOTS_DIR
        / "epsilon_vs_sigma_tradeoff.png"
    )

    plt.savefig(
        epsilon_plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # Plot 4: empirical privacy-utility trade-off
    # ========================================================

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        merged["mean_hit_at_10"],
        merged["mean_token_f1"],
        marker="o",
    )

    for _, row in merged.iterrows():
        plt.annotate(
            f"{row['sigma']:.4g}",
            (
                row["mean_hit_at_10"],
                row["mean_token_f1"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    plt.xlabel(
        "Hit@10 (higher = better utility)"
    )

    plt.ylabel(
        "Vec2Text Token F1 (lower = better privacy)"
    )

    plt.title(
        "Empirical privacy-utility trade-off"
    )

    plt.tight_layout()

    tradeoff_plot_path = (
        PLOTS_DIR
        / "privacy_utility_tradeoff.png"
    )

    plt.savefig(
        tradeoff_plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # Terminal summary
    # ========================================================

    print(
        "\nClean baselines:"
    )

    print(
        f"  Hit@10:              {clean_hit10:.4f}"
    )

    print(
        f"  NDCG@10:             {clean_ndcg10:.4f}"
    )

    print(
        f"  Vec2Text Token F1:   {clean_vec_f1:.4f}"
    )

    print(
        f"  Vec2Text Precision:  {clean_vec_precision:.4f}"
    )

    print(
        "\nPrivacy-utility summary:"
    )

    display_columns = [
        "sigma",
        "mean_hit_at_10",
        "mean_ndcg_at_10",
        "mean_token_f1",
        "mean_token_precision",
        "mean_token_f1_retention",
        "aggregate_f1_reduction",
        "epsilon",
    ]

    print(
        merged[
            display_columns
        ]
        .round(
            {
                "sigma": 4,
                "mean_hit_at_10": 4,
                "mean_ndcg_at_10": 4,
                "mean_token_f1": 4,
                "mean_token_precision": 4,
                "mean_token_f1_retention": 4,
                "aggregate_f1_reduction": 4,
                "epsilon": 2,
            }
        )
        .to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    print(
        output_path
    )

    print(
        utility_plot_path
    )

    print(
        vec_plot_path
    )

    print(
        epsilon_plot_path
    )

    print(
        tradeoff_plot_path
    )

    print(
        "\nReading the trade-off plot:"
        "\n- further right = better retrieval utility"
        "\n- further down = stronger empirical privacy against Vec2Text"
        "\n- there is no single universally optimal sigma; the preferred point "
        "depends on how much utility loss is acceptable."
    )


if __name__ == "__main__":
    main()
