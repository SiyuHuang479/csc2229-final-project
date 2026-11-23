"""
Phase 4A: Formal differential-privacy accounting for Gaussian embedding noise.

We release a unit-normalized text embedding z(x) with isotropic Gaussian noise:

    M(x) = z(x) + N(0, sigma^2 I)

Because ||z(x)||_2 = 1, replacement adjacency gives the global L2 sensitivity

    Delta_2 = sup_{x,x'} ||z(x) - z(x')||_2 <= 2.

For a fixed delta, this script computes the smallest epsilon satisfying the
exact analytic Gaussian mechanism condition from Balle & Wang (ICML 2018):

    delta(epsilon) =
        Phi( Delta/(2 sigma) - epsilon sigma/Delta )
        -
        exp(epsilon)
        Phi( -Delta/(2 sigma) - epsilon sigma/Delta )

The mechanism is (epsilon, delta)-DP when this quantity is <= delta.

Why use the analytic condition?
-------------------------------
Our experiment uses relatively small sigma compared with the worst-case
sensitivity Delta=2, so epsilon is expected to be very large. The classic
Gaussian calibration based on a Gaussian-tail upper bound is not appropriate
for interpreting this low-privacy / large-epsilon regime. The analytic
condition is valid there.

Outputs
-------
results/phase4/dp/dp_accounting.csv
plots/phase4/epsilon_vs_sigma.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import log_ndtr

from experiment_config import SIGMAS


# ============================================================
# Paths / defaults
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "dp"
)

PLOTS_DIR = (
    PROJECT_ROOT
    / "plots"
    / "phase4"
)

DEFAULT_DELTA = 1e-5

# Unit-normalized embeddings imply replacement sensitivity <= 2.
DEFAULT_SENSITIVITY = 2.0


# ============================================================
# Analytic Gaussian mechanism
# ============================================================

def analytic_gaussian_delta(
    epsilon: float,
    sigma: float,
    sensitivity: float,
) -> float:
    """
    Return the exact delta induced by a Gaussian mechanism at a given epsilon.

    Formula:
        Phi(Delta/(2sigma) - epsilon*sigma/Delta)
        -
        exp(epsilon)
        Phi(-Delta/(2sigma) - epsilon*sigma/Delta)

    We evaluate Phi in log-space with scipy.special.log_ndtr so the calculation
    remains numerically stable even when epsilon is very large.
    """

    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")

    if sigma <= 0:
        raise ValueError("sigma must be positive")

    if sensitivity <= 0:
        raise ValueError("sensitivity must be positive")

    delta_over_two_sigma = (
        sensitivity
        / (2.0 * sigma)
    )

    epsilon_sigma_over_delta = (
        epsilon
        * sigma
        / sensitivity
    )

    a = (
        delta_over_two_sigma
        - epsilon_sigma_over_delta
    )

    b = (
        -delta_over_two_sigma
        - epsilon_sigma_over_delta
    )

    # term_1 = Phi(a)
    log_term_1 = log_ndtr(a)
    term_1 = np.exp(log_term_1)

    # term_2 = exp(epsilon) * Phi(b)
    #
    # Compute epsilon + log(Phi(b)) first; this avoids direct exp(epsilon),
    # which would overflow for the very large epsilons expected here.
    log_term_2 = (
        epsilon
        + log_ndtr(b)
    )

    term_2 = np.exp(
        log_term_2
    )

    value = float(
        term_1
        - term_2
    )

    # Tiny negative values can occur from floating-point cancellation.
    return max(
        value,
        0.0,
    )


def solve_epsilon(
    sigma: float,
    delta: float,
    sensitivity: float,
) -> float:
    """
    Find the smallest epsilon such that the analytic Gaussian mechanism
    satisfies the requested delta.

    delta(epsilon) decreases monotonically with epsilon, so:
      1. start with epsilon in [0, 1]
      2. repeatedly double the upper bound
      3. use Brent's root finder on delta(epsilon) - target_delta
    """

    if not (
        0.0
        < delta
        < 1.0
    ):
        raise ValueError(
            "delta must lie strictly between 0 and 1"
        )

    lower = 0.0
    upper = 1.0

    def objective(
        epsilon: float,
    ) -> float:
        return (
            analytic_gaussian_delta(
                epsilon=epsilon,
                sigma=sigma,
                sensitivity=sensitivity,
            )
            - delta
        )

    # If epsilon=0 already meets the target, return 0.
    if objective(lower) <= 0:
        return 0.0

    # Expand until we bracket the root.
    while objective(upper) > 0:
        upper *= 2.0

        if upper > 1e9:
            raise RuntimeError(
                "Could not bracket epsilon root. "
                "Check sigma, delta, and sensitivity."
            )

    epsilon = brentq(
        objective,
        lower,
        upper,
        xtol=1e-10,
        rtol=1e-12,
        maxiter=1000,
    )

    return float(
        epsilon
    )


# ============================================================
# Main
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--delta",
        type=float,
        default=DEFAULT_DELTA,
        help="Target delta. Default: 1e-5",
    )

    parser.add_argument(
        "--sensitivity",
        type=float,
        default=DEFAULT_SENSITIVITY,
        help=(
            "Global L2 sensitivity. "
            "Default: 2 for unit-normalized embeddings "
            "under replacement adjacency."
        ),
    )

    args = parser.parse_args()

    print("=" * 72)
    print("PHASE 4A FORMAL DP ACCOUNTING")
    print("=" * 72)

    print(
        f"\nSensitivity Delta_2: "
        f"{args.sensitivity:g}"
    )

    print(
        f"Target delta: "
        f"{args.delta:g}"
    )

    rows = []

    for sigma in SIGMAS:

        sigma = float(
            sigma
        )

        epsilon = solve_epsilon(
            sigma=sigma,
            delta=args.delta,
            sensitivity=args.sensitivity,
        )

        sensitivity_to_noise = (
            args.sensitivity
            / sigma
        )

        normalized_noise = (
            sigma
            / args.sensitivity
        )

        achieved_delta = (
            analytic_gaussian_delta(
                epsilon=epsilon,
                sigma=sigma,
                sensitivity=args.sensitivity,
            )
        )

        rows.append(
            {
                "sigma": sigma,
                "sensitivity": args.sensitivity,
                "delta": args.delta,
                "epsilon": epsilon,
                "sensitivity_over_sigma": sensitivity_to_noise,
                "sigma_over_sensitivity": normalized_noise,
                "numerical_achieved_delta": achieved_delta,
            }
        )

    results = pd.DataFrame(
        rows
    )

    # ========================================================
    # Save table
    # ========================================================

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
        / "dp_accounting.csv"
    )

    results.to_csv(
        output_path,
        index=False,
    )

    # ========================================================
    # Plot
    # ========================================================

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        results["sigma"],
        results["epsilon"],
        marker="o",
    )

    # Epsilon spans several orders of magnitude here.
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
        f"Analytic Gaussian DP accounting (delta={args.delta:g})"
    )

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plot_path = (
        PLOTS_DIR
        / "epsilon_vs_sigma.png"
    )

    plt.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # Terminal summary
    # ========================================================

    print(
        "\nFormal privacy guarantee:"
    )

    print(
        results[
            [
                "sigma",
                "epsilon",
                "delta",
                "sensitivity_over_sigma",
            ]
        ]
        .round(
            {
                "sigma": 4,
                "epsilon": 3,
                "delta": 8,
                "sensitivity_over_sigma": 2,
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
        plot_path
    )

    print(
        "\nInterpretation:"
        "\nSmaller epsilon means a stronger worst-case DP guarantee."
        "\nVery large epsilon means the formal worst-case guarantee is weak, "
        "even if empirical Vec2Text reconstruction becomes substantially harder."
    )


if __name__ == "__main__":
    main()
