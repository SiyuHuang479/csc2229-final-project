"""
Phase 5 — Query-level robustness prediction.

Question
--------
Does clean query geometry predict empirical Top-k failure under Gaussian
noise, and does competitive density add information beyond the normalized
boundary margin?

This script is reusable across:
    - BEIR datasets, via --dataset
    - retrieval cutoffs, via --k

Examples:
    python src/phase5_robustness_prediction.py --dataset scifact --k 10
    python src/phase5_robustness_prediction.py --dataset nfcorpus --k 10

Preferred inputs
----------------
Canonical Phase 2 and Phase 3 outputs:

    results/{dataset}_query_geometry.csv
    results/{dataset}_noise_query.csv

For backward compatibility, the original SciFact helper merge can still be
used when it already contains the requested columns.

Method
------
Cohort
    Queries with clean Top-k success (failure is only defined for them).
    Main analysis: single-relevant queries.
    Sensitivity: all clean queries and density windows c = 1, 2, 3.

Target
    Binomial:
        n_fail = round(p_fail_at_k * num_trials)

    Logistic regression is fit on trial counts via sample weights.

Models
    margin
        normalized_margin_k

    density
        log1p(density_c)

    margin_density
        normalized_margin_k + log1p(density_c)

    theory
        p_boundary_k used directly (no fitting)

    margin_sigma
        normalized_margin_k + log(sigma)

    margin_density_sigma
        normalized_margin_k + log1p(density_c) + log(sigma)

Validation
----------
5-fold GroupKFold by query_id, so all sigma rows of one query stay in the
same fold.

Density added value
-------------------
Compare:
    margin -> margin_density

and, as the main controlled comparison:
    margin_sigma -> margin_density_sigma

using out-of-fold log-loss, Brier score, AUC, and query-cluster bootstrap
confidence intervals.

Outputs
-------
Legacy SciFact Top-10:
    results/phase5/
    plots/phase5/

Other dataset/k settings:
    results/phase5/{dataset}/k{k}/
    plots/phase5/{dataset}/k{k}/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_config import (  # noqa: E402
    DATASET_NAME as DEFAULT_DATASET_NAME,
    DENSITY_C_VALUES,
    PRIMARY_K as DEFAULT_K,
    PROJECT_ROOT,
    RANDOM_SEED,
    RESULTS_DIR,
    SIGMAS,
)


# ============================================================
# Config
# ============================================================

# Defaults preserve the existing SciFact / Top-10 behavior.
DATASET_NAME = DEFAULT_DATASET_NAME
K = DEFAULT_K

MAIN_DENSITY_C = 2
N_FOLDS = 5
N_BOOTSTRAP = 2000

ROBUST_MAX = 0.10
FRAGILE_MIN = 0.50
LARGE_RESIDUAL = 0.10

EPS = 1e-6

# These are configured from CLI arguments in main().
INPUT_PATH = RESULTS_DIR / "phase3_simple" / "merged_phase3_for_plotting.csv"
OUT_RESULTS_DIR = RESULTS_DIR / "phase5"
OUT_PLOTS_DIR = PROJECT_ROOT / "plots" / "phase5"

MARGIN_COL = f"normalized_margin_{K}"
THEORY_COL = f"p_boundary_{K}"
PFAIL_COL = f"p_fail_at_{K}"
NDCG_COL = "mean_ndcg_at_10"


def parse_args() -> argparse.Namespace:
    """CLI arguments for Phase 6 cross-k / cross-dataset reuse."""
    parser = argparse.ArgumentParser(
        description=(
            "Phase 5 query-level robustness prediction. "
            "Defaults reproduce the original SciFact Top-10 experiment."
        )
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help=f"Dataset name (default: {DEFAULT_DATASET_NAME}).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Top-k cutoff to model (default: {DEFAULT_K}).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Optional merged Phase 2/3 CSV. "
            "For the original SciFact Top-10 run, the legacy input path is used."
        ),
    )
    parser.add_argument(
        "--output-results",
        type=Path,
        default=None,
        help="Optional output directory for CSVs.",
    )
    parser.add_argument(
        "--output-plots",
        type=Path,
        default=None,
        help="Optional output directory for plots.",
    )
    return parser.parse_args()


def configure_runtime(args: argparse.Namespace) -> None:
    """Update dataset/k-dependent globals without changing model logic."""
    global DATASET_NAME, K
    global INPUT_PATH, OUT_RESULTS_DIR, OUT_PLOTS_DIR
    global MARGIN_COL, THEORY_COL, PFAIL_COL, NDCG_COL

    DATASET_NAME = args.dataset
    K = args.k

    if K <= 0:
        raise ValueError(f"--k must be positive; got {K}")

    # Preserve every current Phase 5 path when the user runs the old command.
    is_legacy_run = DATASET_NAME == DEFAULT_DATASET_NAME and K == DEFAULT_K

    if args.input is not None:
        INPUT_PATH = args.input
    elif DATASET_NAME == DEFAULT_DATASET_NAME:
        # Preserve the original SciFact helper-table behavior.
        INPUT_PATH = RESULTS_DIR / "phase3_simple" / "merged_phase3_for_plotting.csv"
    else:
        # For new datasets we normally rebuild directly from canonical
        # Phase 2/3 outputs. This optional helper path is still checked first
        # if such a merged table happens to exist.
        INPUT_PATH = (
            RESULTS_DIR
            / "phase3_simple"
            / DATASET_NAME
            / "merged_phase3_for_plotting.csv"
        )

    if args.output_results is not None:
        OUT_RESULTS_DIR = args.output_results
    elif is_legacy_run:
        OUT_RESULTS_DIR = RESULTS_DIR / "phase5"
    else:
        OUT_RESULTS_DIR = RESULTS_DIR / "phase5" / DATASET_NAME / f"k{K}"

    if args.output_plots is not None:
        OUT_PLOTS_DIR = args.output_plots
    elif is_legacy_run:
        OUT_PLOTS_DIR = PROJECT_ROOT / "plots" / "phase5"
    else:
        OUT_PLOTS_DIR = PROJECT_ROOT / "plots" / "phase5" / DATASET_NAME / f"k{K}"

    MARGIN_COL = f"normalized_margin_{K}"
    THEORY_COL = f"p_boundary_{K}"
    PFAIL_COL = f"p_fail_at_{K}"
    NDCG_COL = "mean_ndcg_at_10"

# Requested comparison: margin / density / margin + density. The *_sigma
# variants add log(sigma) as a control: density's window scales with sigma,
# so in a pooled fit density can partly act as a sigma proxy. The
# sigma-controlled pair is the main test of density's added value.
MODEL_ORDER = ["theory", "margin", "density", "margin_density", "margin_sigma", "margin_density_sigma"]
PLOT_MODELS = ["theory", "margin", "density", "margin_density"]
FITTED_MODELS = MODEL_ORDER[1:]
ADDED_VALUE_PAIRS = [("margin", "margin_density"), ("margin_sigma", "margin_density_sigma")]

# Reference categorical palette (dataviz skill), fixed slot order.
COLORS = {
    "theory": "#52514e",
    "margin": "#2a78d6",
    "density": "#eb6834",
    "margin_density": "#1baf7a",
    "margin_sigma": "#eda100",
    "margin_density_sigma": "#e87ba4",
}
LABELS = {
    "theory": "Theory (P_boundary, no fit)",
    "margin": "Margin only",
    "density": "Density only",
    "margin_density": "Margin + density",
    "margin_sigma": "Margin + log σ",
    "margin_density_sigma": "Margin + density + log σ",
}


def density_col(c: int) -> str:
    return f"density_c{c}"


def feature_cols(model: str, c: int) -> list[str]:
    return {
        "margin": [MARGIN_COL],
        "density": [f"log1p_density_c{c}"],
        "margin_density": [MARGIN_COL, f"log1p_density_c{c}"],
        "margin_sigma": [MARGIN_COL, "log_sigma"],
        "margin_density_sigma": [MARGIN_COL, f"log1p_density_c{c}", "log_sigma"],
    }[model]


# ============================================================
# Data
# ============================================================

def load_analysis_table() -> pd.DataFrame:
    """
    Load the Phase 5 modeling table.

    Preferred path:
        use an explicitly supplied --input table if it already contains the
        requested k columns.

    Canonical fallback:
        if the helper merge is missing or does not contain the requested
        dataset/k columns, rebuild the table directly from the canonical
        Phase 2 and Phase 3 CSVs.
    """

    required = {
        "query_id",
        "sigma",
        "num_trials",
        "num_relevant_docs",
        f"clean_success_at_{K}",
        MARGIN_COL,
        THEORY_COL,
        PFAIL_COL,
        *[density_col(c) for c in DENSITY_C_VALUES],
    }

    df = None

    if INPUT_PATH.exists():
        candidate = pd.read_csv(INPUT_PATH, dtype={"query_id": str})
        if required.issubset(candidate.columns):
            df = candidate
        else:
            missing = sorted(required - set(candidate.columns))
            print(
                f"Input table is missing k={K} columns {missing}; "
                "trying canonical Phase 2/3 outputs instead."
            )

    # Canonical fallback for any dataset.
    #
    # Phase 2 and Phase 3 now write:
    #
    #   results/{dataset}_query_geometry.csv
    #   results/{dataset}_noise_query.csv
    #
    # Therefore Phase 5 can rebuild its modeling table directly without
    # requiring phase3_simple_plots.py for every dataset.
    if df is None:
        geometry_path = RESULTS_DIR / f"{DATASET_NAME}_query_geometry.csv"
        noise_path = RESULTS_DIR / f"{DATASET_NAME}_noise_query.csv"

        if geometry_path.exists() and noise_path.exists():
            geometry = pd.read_csv(geometry_path, dtype={"query_id": str})
            noise = pd.read_csv(noise_path, dtype={"query_id": str})

            geometry_cols = [
                "query_id",
                "sigma",
                "num_relevant_docs",
                f"clean_success_at_{K}",
                f"margin_{K}",
                MARGIN_COL,
                *[density_col(c) for c in DENSITY_C_VALUES],
                THEORY_COL,
            ]
            noise_cols = [
                "query_id",
                "sigma",
                "num_trials",
                PFAIL_COL,
            ]

            # NDCG is optional outside k=10.
            if NDCG_COL in noise.columns:
                noise_cols.append(NDCG_COL)

            missing_geometry = sorted(set(geometry_cols) - set(geometry.columns))
            missing_noise = sorted(set(noise_cols) - set(noise.columns))

            if missing_geometry or missing_noise:
                parts = []
                if missing_geometry:
                    parts.append(f"Phase 2 missing {missing_geometry}")
                if missing_noise:
                    parts.append(f"Phase 3 missing {missing_noise}")
                raise ValueError(
                    f"Canonical outputs do not yet support dataset={DATASET_NAME}, k={K}: "
                    + "; ".join(parts)
                    + "\nFor a new k such as k=20, rerun Phases 2-3 after adding it to TOP_K_VALUES."
                )

            df = geometry[geometry_cols].merge(
                noise[noise_cols],
                on=["query_id", "sigma"],
                how="inner",
                validate="one_to_one",
            )
            df["is_single_relevant"] = df["num_relevant_docs"] == 1

            print(
                "Built Phase 5 table directly from canonical outputs: "
                f"{geometry_path.name} + {noise_path.name}"
            )

    if df is None:
        if not INPUT_PATH.exists():
            raise FileNotFoundError(
                f"Phase 5 input not found: {INPUT_PATH}\n"
                "Run/prepare matching Phase 2/3 outputs first, or pass --input."
            )
        raise ValueError(
            f"Could not build Phase 5 input for dataset={DATASET_NAME}, k={K}. "
            "Ensure the matching Phase 2 and Phase 3 canonical outputs exist "
            "and contain the requested k columns."
        )

    # Some helper tables already contain this convenience flag; canonical
    # Phase 2/3 outputs do not, so derive it when needed.
    if "is_single_relevant" not in df.columns:
        df["is_single_relevant"] = df["num_relevant_docs"] == 1

    expected_sigmas = np.round(np.array(SIGMAS), 8)
    found_sigmas = np.sort(df["sigma"].round(8).unique())
    if not np.array_equal(found_sigmas, np.sort(expected_sigmas)):
        raise ValueError(f"Sigma grid mismatch: {found_sigmas} vs {expected_sigmas}")

    df = df[df[f"clean_success_at_{K}"] == 1].copy()

    df["dataset"] = DATASET_NAME
    df["n_fail"] = np.rint(df[PFAIL_COL] * df["num_trials"]).astype(int)
    df["n_survive"] = df["num_trials"] - df["n_fail"]
    for c in DENSITY_C_VALUES:
        df[f"log1p_density_c{c}"] = np.log1p(df[density_col(c)])
    df["log_sigma"] = np.log(df["sigma"])
    df["theory_residual"] = df[PFAIL_COL] - df[THEORY_COL]
    df["empirical_label"] = to_label(df[PFAIL_COL].to_numpy())

    return df.sort_values(["query_id", "sigma"]).reset_index(drop=True)


def to_label(p: np.ndarray, robust_max: float = ROBUST_MAX, fragile_min: float = FRAGILE_MIN) -> np.ndarray:
    return np.where(p < robust_max, "robust", np.where(p > fragile_min, "fragile", "uncertain"))


def to_binary_label(p: np.ndarray) -> np.ndarray:
    """Two-class labelling from the original plan: fragile iff P_fail > FRAGILE_MIN."""
    return np.where(p > FRAGILE_MIN, "fragile", "robust")


# ============================================================
# Binomial logistic regression
# ============================================================

def expand_binomial(X: np.ndarray, n_fail: np.ndarray, n_survive: np.ndarray):
    """Each row becomes (y=1, weight=n_fail) and (y=0, weight=n_survive)."""
    X2 = np.vstack([X, X])
    y2 = np.concatenate([np.ones(len(X)), np.zeros(len(X))])
    w2 = np.concatenate([n_fail, n_survive]).astype(float)
    keep = w2 > 0
    return X2[keep], y2[keep], w2[keep]


def fit_binomial(X, n_fail, n_survive):
    X2, y2, w2 = expand_binomial(X, n_fail, n_survive)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=np.inf, solver="lbfgs", max_iter=10_000),
    )
    model.fit(X2, y2, logisticregression__sample_weight=w2)
    return model


def binomial_loglik(p, n_fail, n_survive) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(np.sum(n_fail * np.log(p) + n_survive * np.log(1 - p)))


def evaluate(p, df: pd.DataFrame) -> dict:
    """Metrics for predicted failure probabilities p against the rows of df."""
    n_fail = df["n_fail"].to_numpy()
    n_survive = df["n_survive"].to_numpy()
    p_emp = df[PFAIL_COL].to_numpy()
    total_trials = float(np.sum(n_fail + n_survive))

    out = {
        "n_rows": len(df),
        "n_queries": df["query_id"].nunique(),
        "mean_p_fail": float(p_emp.mean()),
        "mean_pred": float(np.mean(p)),
        "logloss_per_trial": -binomial_loglik(p, n_fail, n_survive) / total_trials,
        "brier_vs_p_fail": float(np.mean((p - p_emp) ** 2)),
        "mae_vs_p_fail": float(np.mean(np.abs(p - p_emp))),
    }

    # Trial-level AUC: P(a failing trial's query scores above a surviving one's).
    _, y2, w2 = expand_binomial(np.zeros((len(df), 1)), n_fail, n_survive)
    p2 = np.concatenate([p, p])[np.concatenate([n_fail, n_survive]) > 0]
    out["auc_trial"] = (
        float(roc_auc_score(y2, p2, sample_weight=w2)) if len(np.unique(y2)) == 2 else np.nan
    )

    # Row-level AUC for the fragile label (P_fail > 0.5).
    fragile = (p_emp > FRAGILE_MIN).astype(int)
    out["n_fragile"] = int(fragile.sum())
    out["auc_fragile"] = (
        float(roc_auc_score(fragile, p)) if 0 < fragile.sum() < len(fragile) else np.nan
    )
    return out


def oof_predictions(df: pd.DataFrame, model: str, c: int) -> np.ndarray:
    """
    Out-of-fold predictions with all sigma rows of a query in the same fold.

    Edge case:
        At very low noise, a training fold can contain zero observed failures
        (or, less commonly, zero survivals). LogisticRegression cannot fit a
        one-class target. In that case, use the training fold's empirical
        binomial event rate as a constant prediction for the held-out fold.

        This keeps the fold strictly out-of-sample and avoids dropping low-sigma
        settings. Normal folds still use the exact same logistic model as before.
    """
    cols = feature_cols(model, c)
    X = df[cols].to_numpy(dtype=float)
    groups = df["query_id"].to_numpy()
    pred = np.full(len(df), np.nan)

    unique_groups = np.unique(groups)
    n_splits = min(N_FOLDS, len(unique_groups))
    if n_splits < 2:
        raise ValueError(
            f"Need at least 2 unique query groups for OOF prediction; "
            f"got {len(unique_groups)}."
        )

    folds = GroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    for train_idx, test_idx in folds.split(X, groups=groups):
        tr = df.iloc[train_idx]

        n_fail_train = tr["n_fail"].to_numpy()
        n_survive_train = tr["n_survive"].to_numpy()

        total_fail = float(n_fail_train.sum())
        total_survive = float(n_survive_train.sum())
        total_trials = total_fail + total_survive

        # Logistic regression requires both outcome classes to have
        # positive sample weight. If one class is absent, the training
        # fold contains no information for estimating feature effects.
        # Use its empirical event rate as an out-of-sample constant.
        if total_fail == 0.0 or total_survive == 0.0:
            constant_p = (
                total_fail / total_trials
                if total_trials > 0
                else 0.5
            )
            pred[test_idx] = np.clip(
                constant_p,
                EPS,
                1.0 - EPS,
            )
            continue

        fitted = fit_binomial(
            X[train_idx],
            n_fail_train,
            n_survive_train,
        )
        pred[test_idx] = fitted.predict_proba(
            X[test_idx]
        )[:, 1]

    if np.isnan(pred).any():
        raise RuntimeError(
            "OOF prediction produced missing values. "
            "Check GroupKFold coverage."
        )

    return pred


def all_predictions(df: pd.DataFrame, c: int) -> dict[str, np.ndarray]:
    preds = {"theory": np.clip(df[THEORY_COL].to_numpy(dtype=float), EPS, 1 - EPS)}
    for m in FITTED_MODELS:
        preds[m] = oof_predictions(df, m, c)
    return preds


# ============================================================
# Density added value
# ============================================================

def bootstrap_logloss_gain(df: pd.DataFrame, p_base, p_full, rng) -> tuple[float, float, float]:
    """Query-cluster bootstrap of OOF log-loss(base) - log-loss(full), per trial."""
    n_fail = df["n_fail"].to_numpy()
    n_survive = df["n_survive"].to_numpy()

    def per_row_nll(p):
        p = np.clip(p, EPS, 1 - EPS)
        return -(n_fail * np.log(p) + n_survive * np.log(1 - p))

    gain_rows = pd.DataFrame({
        "query_id": df["query_id"].to_numpy(),
        "gain": per_row_nll(p_base) - per_row_nll(p_full),
        "trials": n_fail + n_survive,
    }).groupby("query_id")[["gain", "trials"]].sum()

    gain = gain_rows["gain"].to_numpy()
    trials = gain_rows["trials"].to_numpy()
    point = gain.sum() / trials.sum()

    idx = rng.integers(0, len(gain), size=(N_BOOTSTRAP, len(gain)))
    boot = gain[idx].sum(axis=1) / trials[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def likelihood_ratio_test(df: pd.DataFrame, c: int, base: str, full: str) -> dict:
    n_fail = df["n_fail"].to_numpy()
    n_survive = df["n_survive"].to_numpy()
    ll = {}
    for m in [base, full]:
        X = df[feature_cols(m, c)].to_numpy(dtype=float)
        fitted = fit_binomial(X, n_fail, n_survive)
        ll[m] = binomial_loglik(fitted.predict_proba(X)[:, 1], n_fail, n_survive)
    stat = 2 * (ll[full] - ll[base])
    return {
        "lr_statistic": stat,
        "lr_df": 1,
        "lr_p_value_naive": float(chi2.sf(stat, df=1)),
    }


def coefficients(df: pd.DataFrame, c: int, cohort: str) -> list[dict]:
    rows = []
    for m in FITTED_MODELS:
        cols = feature_cols(m, c)
        X = df[cols].to_numpy(dtype=float)
        fitted = fit_binomial(X, df["n_fail"].to_numpy(), df["n_survive"].to_numpy())
        scaler = fitted.named_steps["standardscaler"]
        lr = fitted.named_steps["logisticregression"]
        for name, beta_std, scale in zip(cols, lr.coef_[0], scaler.scale_):
            rows.append({
                "cohort": cohort, "density_c": c, "model": m, "feature": name,
                "coef_standardized": beta_std, "coef_raw": beta_std / scale,
            })
        rows.append({
            "cohort": cohort, "density_c": c, "model": m, "feature": "intercept_standardized",
            "coef_standardized": lr.intercept_[0], "coef_raw": np.nan,
        })
    return rows


# ============================================================
# Residual analysis
# ============================================================

def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y after linearly removing rank(z) from each."""
    rx, ry, rz = (pd.Series(v).rank().to_numpy() for v in (x, y, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def residual_analysis(df: pd.DataFrame, c: int, rng) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dcol = density_col(c)
    res = df["theory_residual"].to_numpy()

    # 1. Density bins.
    bins = [-0.5, 0.5, 2.5, 10.5, 50.5, np.inf]
    names = ["0", "1-2", "3-10", "11-50", ">50"]
    binned = df.assign(density_bin=pd.cut(df[dcol], bins=bins, labels=names))
    by_bin = (
        binned.groupby("density_bin", observed=True)
        .agg(
            n_rows=("theory_residual", "size"),
            mean_density=(dcol, "mean"),
            median_margin=(MARGIN_COL, "median"),
            mean_p_fail=(PFAIL_COL, "mean"),
            mean_p_theory=(THEORY_COL, "mean"),
            mean_residual=("theory_residual", "mean"),
            mean_abs_residual=("theory_residual", lambda s: s.abs().mean()),
            frac_large_residual=("theory_residual", lambda s: (s.abs() > LARGE_RESIDUAL).mean()),
        )
        .reset_index()
    )

    # 2. Partial correlation residual ~ density | margin, pooled and per sigma.
    corr_rows = []
    queries = df["query_id"].unique()
    q_index = {q: df.index[df["query_id"] == q].to_numpy() for q in queries}

    point = partial_spearman(df[dcol], res, df[MARGIN_COL])
    boot = []
    for _ in range(500):
        sample = rng.choice(queries, size=len(queries), replace=True)
        idx = np.concatenate([q_index[q] for q in sample])
        sub = df.loc[idx]
        boot.append(partial_spearman(sub[dcol], sub["theory_residual"], sub[MARGIN_COL]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    corr_rows.append({
        "sigma": "pooled",
        "spearman_residual_density": spearmanr(df[dcol], res).statistic,
        "partial_spearman_given_margin": point,
        "partial_ci_low": lo, "partial_ci_high": hi,
    })
    for sigma, sub in df.groupby("sigma"):
        corr_rows.append({
            "sigma": sigma,
            "spearman_residual_density": spearmanr(sub[dcol], sub["theory_residual"]).statistic,
            "partial_spearman_given_margin": partial_spearman(
                sub[dcol], sub["theory_residual"], sub[MARGIN_COL]
            ),
            "partial_ci_low": np.nan, "partial_ci_high": np.nan,
        })

    # 3. Does density predict large |residual| beyond margin? (binary, OOF AUC)
    large = (np.abs(res) > LARGE_RESIDUAL).astype(int)
    tmp = df.assign(n_fail=large, n_survive=1 - large)
    large_rows = []
    for m in FITTED_MODELS:
        p = oof_predictions(tmp, m, c)
        large_rows.append({
            "model": m,
            "n_large_residual": int(large.sum()),
            "auc_large_residual": float(roc_auc_score(large, p)),
        })

    return by_bin, pd.DataFrame(corr_rows), pd.DataFrame(large_rows)


# ============================================================
# Labels
# ============================================================

def label_tables(df: pd.DataFrame, pred_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.assign(predicted_label=to_label(df[pred_col].to_numpy()))

    order = ["robust", "uncertain", "fragile"]
    conf = (
        df.groupby(["sigma", "predicted_label", "empirical_label"]).size()
        .unstack("empirical_label", fill_value=0)
        .reindex(columns=order, fill_value=0)
        .reset_index()
        .rename(columns={o: f"empirical_{o}" for o in order})
    )
    agree = (
        df.groupby("sigma")
        .apply(lambda g: (g["predicted_label"] == g["empirical_label"]).mean(), include_groups=False)
        .rename("label_agreement")
        .reset_index()
    )
    conf = conf.merge(agree, on="sigma")

    def break_sigma(g: pd.DataFrame, col: str) -> float:
        hit = g.loc[g[col] > FRAGILE_MIN, "sigma"]
        return float(hit.min()) if len(hit) else np.nan

    q = []
    for qid, g in df.groupby("query_id"):
        q.append({
            "query_id": qid,
            "dataset": g["dataset"].iloc[0],
            "num_relevant_docs": int(g["num_relevant_docs"].iloc[0]),
            f"clean_margin_{K}": float(g[f"margin_{K}"].iloc[0]),
            "predicted_break_sigma": break_sigma(g, pred_col),
            "empirical_break_sigma": break_sigma(g, PFAIL_COL),
            "predicted_label_at_max_sigma": g.loc[g["sigma"].idxmax(), "predicted_label"],
            "empirical_label_at_max_sigma": g.loc[g["sigma"].idxmax(), "empirical_label"],
            "mean_ndcg_at_10_max_sigma": (
                float(g.loc[g["sigma"].idxmax(), NDCG_COL])
                if NDCG_COL in g.columns
                else np.nan
            ),
        })
    queries = pd.DataFrame(q)
    queries["overall_prediction"] = np.where(
        queries["predicted_break_sigma"].isna(), "non-fragile over grid", "fragile within grid"
    )
    return conf, queries, df["predicted_label"]


def binary_label_table(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """Per-sigma confusion for the two-class (plan) labelling."""
    rows = []
    for sigma, g in df.groupby("sigma"):
        pred = to_binary_label(g[pred_col].to_numpy()) == "fragile"
        emp = to_binary_label(g[PFAIL_COL].to_numpy()) == "fragile"
        tp, fp = int((pred & emp).sum()), int((pred & ~emp).sum())
        fn, tn = int((~pred & emp).sum()), int((~pred & ~emp).sum())
        rows.append({
            "sigma": sigma, "n": len(g),
            "pred_fragile_emp_fragile": tp, "pred_fragile_emp_robust": fp,
            "pred_robust_emp_fragile": fn, "pred_robust_emp_robust": tn,
            "accuracy": (tp + tn) / len(g),
            "fragile_precision": tp / (tp + fp) if tp + fp else np.nan,
            "fragile_recall": tp / (tp + fn) if tp + fn else np.nan,
        })
    return pd.DataFrame(rows)


def threshold_sensitivity(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """Three-class label agreement and robust<->fragile swaps across threshold choices."""
    rows = []
    p_pred = df[pred_col].to_numpy()
    p_emp = df[PFAIL_COL].to_numpy()
    for robust_max in (0.05, 0.10, 0.20):
        for fragile_min in (0.30, 0.50, 0.70):
            pred = to_label(p_pred, robust_max, fragile_min)
            emp = to_label(p_emp, robust_max, fragile_min)
            for scope, mask in [("all_sigma", np.ones(len(df), bool)),
                                ("sigma_0.02", np.isclose(df["sigma"], 0.02)),
                                ("sigma_0.05", np.isclose(df["sigma"], 0.05))]:
                pm, em = pred[mask], emp[mask]
                rows.append({
                    "robust_max": robust_max, "fragile_min": fragile_min, "scope": scope,
                    "n": int(mask.sum()),
                    "frac_emp_robust": float(np.mean(em == "robust")),
                    "frac_emp_uncertain": float(np.mean(em == "uncertain")),
                    "frac_emp_fragile": float(np.mean(em == "fragile")),
                    "agreement": float(np.mean(pm == em)),
                    "pred_robust_emp_fragile": int(np.sum((pm == "robust") & (em == "fragile"))),
                    "pred_fragile_emp_robust": int(np.sum((pm == "fragile") & (em == "robust"))),
                })
    return pd.DataFrame(rows)


# ============================================================
# Plots
# ============================================================

def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9a9994")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(True, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_calibration(df: pd.DataFrame, preds: dict, path: Path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], color="#bdbcb6", linewidth=1, linestyle=":", label="Perfect calibration")
    for m in PLOT_MODELS:
        p = preds[m]
        bins = pd.qcut(p, q=12, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": df[PFAIL_COL].to_numpy(), "b": bins}).groupby("b", observed=True).mean()
        ax.plot(g["p"], g["y"], marker="o", markersize=5, linewidth=2, color=COLORS[m],
                linestyle="--" if m == "theory" else "-", label=LABELS[m])
    ax.set_xlabel(f"Predicted P_fail@{K} (out-of-fold, binned)")
    ax.set_ylabel(f"Empirical P_fail@{K}")
    ax.set_title("Calibration — single-relevant clean queries, all σ", fontsize=11, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_auc_logloss(by_sigma: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, title in [
        (axes[0], "auc_trial", "Trial-level AUC (higher is better)"),
        (axes[1], "logloss_per_trial", "Log-loss per trial (lower is better)"),
    ]:
        for m in PLOT_MODELS:
            s = by_sigma[by_sigma["model"] == m]
            ax.plot(s["sigma"], s[metric], marker="o", markersize=5, linewidth=2, color=COLORS[m],
                    linestyle="--" if m == "theory" else "-", label=LABELS[m])
        ax.set_xlabel("σ")
        ax.set_title(title, fontsize=11, loc="left")
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_residual_vs_density(df: pd.DataFrame, c: int, path: Path):
    tercile = pd.qcut(df[MARGIN_COL], q=3, labels=["low margin", "mid margin", "high margin"])
    tercile_colors = {"low margin": "#2a78d6", "mid margin": "#eb6834", "high margin": "#1baf7a"}
    x = df[f"log1p_density_c{c}"].to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    jitter = rng.uniform(-0.08, 0.08, size=len(x))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.axhline(0, color="#9a9994", linewidth=1)
    for t, col in tercile_colors.items():
        mask = (tercile == t).to_numpy()
        ax.scatter(x[mask] + jitter[mask], df["theory_residual"].to_numpy()[mask], s=10, alpha=0.35,
                   color=col, edgecolors="none", label=t)
    bins = pd.cut(df[density_col(c)], bins=[-0.5, 0.5, 2.5, 10.5, 50.5, np.inf])
    g = df.assign(b=bins).groupby("b", observed=True).agg(
        x=(f"log1p_density_c{c}", "mean"), y=("theory_residual", "mean"))
    ax.plot(g["x"], g["y"], color="#0b0b0b", marker="o", markersize=7, linewidth=2,
            label="Mean residual per density bin")
    ax.set_xlabel(f"log(1 + density_c{c})")
    ax.set_ylabel("P_fail empirical − P_boundary (theory)")
    ax.set_title("Theory residual vs competitive density", fontsize=11, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, markerscale=1.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_density_gain(per_sigma: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    s = per_sigma.pivot(index="sigma", columns="model", values="logloss_per_trial")
    gain = (s["margin"] - s["margin_density"]) / s["margin"] * 100
    ax.axhline(0, color="#9a9994", linewidth=1)
    ax.plot(gain.index, gain.values, marker="o", markersize=6, linewidth=2, color=COLORS["margin_density"])
    ax.set_xlabel("σ")
    ax.set_ylabel("Log-loss reduction from adding density (%)")
    ax.set_title("Density's added value at fixed σ (per-σ refit, OOF)", fontsize=11, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    configure_runtime(args)

    OUT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    print(
        f"Phase 5 config: dataset={DATASET_NAME}, k={K}, "
        f"input={INPUT_PATH}"
    )

    table = load_analysis_table()
    cohorts = {
        "single_relevant": table[table["is_single_relevant"]].reset_index(drop=True),
        "all_clean": table,
    }
    main_df = cohorts["single_relevant"]
    c = MAIN_DENSITY_C

    # ---------- Pooled model comparison (all cohorts x density c) ----------
    comparison, added_value, coef_rows = [], [], []
    main_preds = None
    for cohort, df in cohorts.items():
        for dc in DENSITY_C_VALUES:
            if cohort != "single_relevant" and dc != c:
                continue
            preds = all_predictions(df, dc)
            metrics = {m: evaluate(preds[m], df) for m in MODEL_ORDER}
            for m in MODEL_ORDER:
                comparison.append({"cohort": cohort, "density_c": dc, "model": m, **metrics[m]})

            for base, full in ADDED_VALUE_PAIRS:
                point, lo, hi = bootstrap_logloss_gain(df, preds[base], preds[full], rng)
                base_ll = metrics[base]["logloss_per_trial"]
                added_value.append({
                    "cohort": cohort, "density_c": dc, "base_model": base, "full_model": full,
                    "oof_logloss_base": base_ll,
                    "oof_logloss_full": metrics[full]["logloss_per_trial"],
                    "oof_logloss_gain": point, "gain_ci_low": lo, "gain_ci_high": hi,
                    "relative_gain_pct": 100 * point / base_ll,
                    "oof_brier_base": metrics[base]["brier_vs_p_fail"],
                    "oof_brier_full": metrics[full]["brier_vs_p_fail"],
                    "oof_auc_trial_base": metrics[base]["auc_trial"],
                    "oof_auc_trial_full": metrics[full]["auc_trial"],
                    **likelihood_ratio_test(df, dc, base, full),
                })
            coef_rows += coefficients(df, dc, cohort)

            if cohort == "single_relevant" and dc == c:
                main_preds = preds

    comparison = pd.DataFrame(comparison)
    added_value = pd.DataFrame(added_value)

    # ---------- Pooled OOF predictions evaluated within each sigma ----------
    by_sigma = []
    for sigma, idx in main_df.groupby("sigma").groups.items():
        sub = main_df.loc[idx]
        for m in MODEL_ORDER:
            by_sigma.append({"sigma": sigma, "model": m, **evaluate(main_preds[m][idx], sub)})
    by_sigma = pd.DataFrame(by_sigma)

    # ---------- Per-sigma refits ----------
    # Low-sigma folds may contain only one outcome class; oof_predictions()
    # handles those folds with an out-of-sample constant-rate fallback.
    per_sigma = []
    for sigma, sub in main_df.groupby("sigma"):
        sub = sub.reset_index(drop=True)
        for m in ["margin", "density", "margin_density"]:  # sigma is fixed here
            per_sigma.append({"sigma": sigma, "model": m, **evaluate(oof_predictions(sub, m, c), sub)})
    per_sigma = pd.DataFrame(per_sigma)

    # ---------- Residuals ----------
    by_bin, partial_corr, large_res = residual_analysis(main_df, c, rng)

    # ---------- Labels (best fitted model by OOF log-loss) ----------
    main_block = comparison[(comparison["cohort"] == "single_relevant") & (comparison["density_c"] == c)]
    best_model = (
        main_block[main_block["model"].isin(FITTED_MODELS)]
        .sort_values("logloss_per_trial")["model"].iloc[0]
    )
    analysis = main_df.copy()
    for m in MODEL_ORDER:
        analysis[f"pred_{m}"] = main_preds[m]
    confusion, query_labels, predicted_label = label_tables(analysis, f"pred_{best_model}")
    analysis["predicted_label"] = predicted_label.to_numpy()
    analysis["empirical_label_binary"] = to_binary_label(analysis[PFAIL_COL].to_numpy())
    analysis["predicted_label_binary"] = to_binary_label(analysis[f"pred_{best_model}"].to_numpy())
    binary_conf = binary_label_table(analysis, f"pred_{best_model}")
    sensitivity = threshold_sensitivity(analysis, f"pred_{best_model}")
    analysis["label_model"] = best_model

    # ---------- Save ----------
    keep_cols = [
        "query_id", "dataset", "sigma", "num_relevant_docs", "is_single_relevant",
        f"margin_{K}", MARGIN_COL, *[density_col(x) for x in DENSITY_C_VALUES],
        THEORY_COL, "num_trials", "n_fail", PFAIL_COL, "theory_residual",
        *([NDCG_COL] if NDCG_COL in analysis.columns else []),
        *[f"pred_{m}" for m in MODEL_ORDER], "empirical_label", "predicted_label", "label_model",
        "empirical_label_binary", "predicted_label_binary",
    ]
    analysis[keep_cols].to_csv(OUT_RESULTS_DIR / "analysis_table.csv", index=False)
    comparison.to_csv(OUT_RESULTS_DIR / "model_comparison.csv", index=False)
    by_sigma.to_csv(OUT_RESULTS_DIR / "model_comparison_by_sigma.csv", index=False)
    per_sigma.to_csv(OUT_RESULTS_DIR / "per_sigma_refit.csv", index=False)
    pd.DataFrame(coef_rows).to_csv(OUT_RESULTS_DIR / "coefficients.csv", index=False)
    added_value.to_csv(OUT_RESULTS_DIR / "density_added_value.csv", index=False)
    by_bin.to_csv(OUT_RESULTS_DIR / "residual_by_density_bin.csv", index=False)
    partial_corr.to_csv(OUT_RESULTS_DIR / "residual_partial_correlation.csv", index=False)
    large_res.to_csv(OUT_RESULTS_DIR / "large_residual_prediction.csv", index=False)
    confusion.to_csv(OUT_RESULTS_DIR / "label_confusion_by_sigma.csv", index=False)
    binary_conf.to_csv(OUT_RESULTS_DIR / "label_binary_by_sigma.csv", index=False)
    sensitivity.to_csv(OUT_RESULTS_DIR / "label_threshold_sensitivity.csv", index=False)
    query_labels.to_csv(OUT_RESULTS_DIR / "query_labels.csv", index=False)

    plot_calibration(main_df, main_preds, OUT_PLOTS_DIR / "calibration.png")
    plot_auc_logloss(by_sigma, OUT_PLOTS_DIR / "auc_logloss_vs_sigma.png")
    plot_residual_vs_density(main_df, c, OUT_PLOTS_DIR / "residual_vs_density.png")
    plot_density_gain(per_sigma, OUT_PLOTS_DIR / "density_gain_by_sigma.png")

    # ---------- Console summary ----------
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(f"Cohort sizes: " + ", ".join(f"{k}={v['query_id'].nunique()} queries" for k, v in cohorts.items()))
    print("\nPooled OOF model comparison:")
    print(comparison[["cohort", "density_c", "model", "logloss_per_trial", "brier_vs_p_fail",
                      "auc_trial", "auc_fragile"]].round(4).to_string(index=False))
    print("\nDensity added value:")
    print(added_value[["cohort", "density_c", "base_model", "full_model", "oof_logloss_base",
                       "oof_logloss_full", "relative_gain_pct", "gain_ci_low", "gain_ci_high",
                       "oof_auc_trial_base", "oof_auc_trial_full"]].round(5).to_string(index=False))
    print("\nPer-sigma refit (log-loss per trial):")
    print(per_sigma.pivot(index="sigma", columns="model", values="logloss_per_trial").round(4))
    print("\nResidual by density bin:")
    print(by_bin.round(4).to_string(index=False))
    print("\nResidual partial correlation:")
    print(partial_corr.round(3).to_string(index=False))
    print("\nLarge-residual prediction:")
    print(large_res.round(3).to_string(index=False))
    print(f"\nLabels from model: {best_model}")
    print(confusion.to_string(index=False))
    print("\nTwo-class labels (fragile iff P_fail > 0.5):")
    print(binary_conf.round(3).to_string(index=False))
    print("\nThreshold sensitivity:")
    print(sensitivity.round(3).to_string(index=False))
    print("\nQuery-level:", query_labels["overall_prediction"].value_counts().to_dict())


if __name__ == "__main__":
    main()
