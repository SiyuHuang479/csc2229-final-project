#!/usr/bin/env python3
"""Phase 6: cross-dataset / cross-k generalization analysis.

Reads existing Phase 2/3/5 outputs only. It does not rerun embeddings,
retrieval, Gaussian-noise Monte Carlo, or robustness models.

Main outputs
------------
results/phase6/
  cross_dataset_utility.csv
  theory_generalization.csv
  model_comparison.csv
  density_added_value.csv
  relevance_redundancy.csv

plots/phase6/
  failure_vs_sigma_k5.png
  failure_vs_sigma_k10.png
  failure_vs_sigma_k20.png
  theory_vs_empirical_<dataset>_k10.png
  model_logloss_comparison.png
  density_gain_heatmap.png
  relevance_redundancy_<dataset>.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATASETS = ("scifact", "nfcorpus", "fiqa")
KS = (5, 10, 20)
DENSITY_C = 2
PRIMARY_K = 10
RELEVANCE_SIGMAS = (0.01, 0.02, 0.05)

DISPLAY = {
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "fiqa": "FiQA",
}

MODELS = (
    "theory",
    "margin",
    "density",
    "margin_density",
    "margin_sigma",
    "margin_density_sigma",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--ks", nargs="+", type=int, default=list(KS))
    parser.add_argument("--density-c", type=int, default=DENSITY_C)
    parser.add_argument("--primary-k", type=int, default=PRIMARY_K)
    return parser.parse_args()


def project_root(args):
    if args.project_root is not None:
        return args.project_root.resolve()
    # Intended location: <repo>/src/phase6_generalization_analysis.py
    return Path(__file__).resolve().parents[1]


def name(dataset):
    return DISPLAY.get(dataset, dataset)


def require(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return path


def first_col(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def query_col(df):
    col = first_col(df, ["query_id", "query-id", "qid", "queryid", "_id"])
    if col is None:
        raise KeyError(f"No query id column. Columns: {list(df.columns)}")
    return col


def sigma_col(df):
    col = first_col(df, ["sigma", "noise_sigma"])
    if col is None:
        raise KeyError(f"No sigma column. Columns: {list(df.columns)}")
    return col


def clean_success_col(df, k):
    candidates = [
        f"clean_success_at_{k}",
        f"clean_success_{k}",
        f"clean_success@{k}",
        f"clean_hit_at_{k}",
    ]
    col = first_col(df, candidates)
    if col is not None:
        return col
    pat = re.compile(rf"clean.*success.*(?:at_|@)?{k}$", re.I)
    hits = [c for c in df.columns if pat.search(str(c))]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"No clean-success column for k={k}")


def p_fail_col(df, k):
    candidates = [
        f"p_fail_at_{k}",
        f"p_fail_{k}",
        f"p_fail_k{k}",
    ]
    col = first_col(df, candidates)
    if col is not None:
        return col
    pat = re.compile(rf"p.*fail.*(?:at_|k)?{k}$", re.I)
    hits = [c for c in df.columns if pat.search(str(c))]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"No P_fail column for k={k}")


def p_boundary_col(df, k):
    candidates = [f"p_boundary_{k}", f"p_boundary_at_{k}", f"p_boundary_k{k}"]
    col = first_col(df, candidates)
    if col is not None:
        return col
    pat = re.compile(rf"p.*boundary.*(?:at_|k)?{k}$", re.I)
    hits = [c for c in df.columns if pat.search(str(c))]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"No P_boundary column for k={k}")


def safe_spearman(x, y):
    mask = x.notna() & y.notna()
    if mask.sum() < 3:
        return np.nan
    a = x[mask].to_numpy(float)
    b = y[mask].to_numpy(float)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return np.nan
    return float(spearmanr(a, b).statistic)


def save_fig(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Canonical Phase 2/3 loaders
# ---------------------------------------------------------------------------

def load_geometry(results, dataset):
    return pd.read_csv(require(results / f"{dataset}_query_geometry.csv"))


def load_noise_query(results, dataset):
    return pd.read_csv(require(results / f"{dataset}_noise_query.csv"))


def load_noise_metrics(results, dataset):
    return pd.read_csv(require(results / f"{dataset}_noise_metrics.csv"))


def merge_geometry_noise(geometry, noise):
    g = geometry.rename(
        columns={query_col(geometry): "query_id", sigma_col(geometry): "sigma"}
    ).copy()
    n = noise.rename(
        columns={query_col(noise): "query_id", sigma_col(noise): "sigma"}
    ).copy()

    shared = (set(g.columns) & set(n.columns)) - {"query_id", "sigma"}
    n = n.drop(columns=list(shared), errors="ignore")

    out = g.merge(n, on=["query_id", "sigma"], how="inner", validate="one_to_one")
    if out.empty:
        raise ValueError("Geometry/noise merge produced zero rows")
    return out


# ---------------------------------------------------------------------------
# Phase 5 CSV discovery by schema
# ---------------------------------------------------------------------------

def classify_csv(path):
    try:
        head = pd.read_csv(path, nrows=5)
    except Exception:
        return None
    cols = set(head.columns)

    if {"cohort", "density_c", "model", "logloss_per_trial"}.issubset(cols):
        return "model_comparison"
    if {
        "cohort", "density_c", "base_model", "full_model",
        "oof_logloss_base", "oof_logloss_full", "relative_gain_pct",
    }.issubset(cols):
        return "density_added_value"
    return None


def phase5_dirs(root, dataset, k):
    dirs = [
        root / dataset / f"k{k}",
        root / dataset / f"k_{k}",
    ]
    # Legacy SciFact k=10 Phase 5 outputs may live directly in results/phase5/.
    if dataset == "scifact" and k == 10:
        dirs.append(root)
    return [d for d in dirs if d.exists()]


def find_phase5_csv(root, dataset, k, kind):
    for directory in phase5_dirs(root, dataset, k):
        for path in sorted(directory.glob("*.csv")):
            if classify_csv(path) == kind:
                return path

    # Fallback for slightly different directory layouts.
    if root.exists():
        for path in sorted(root.rglob("*.csv")):
            s = str(path).lower()
            if dataset not in s:
                continue
            if f"k{k}" not in s and f"k_{k}" not in s:
                continue
            if classify_csv(path) == kind:
                return path

    raise FileNotFoundError(
        f"Could not find Phase 5 {kind} CSV for dataset={dataset}, k={k}"
    )


# ---------------------------------------------------------------------------
# Table 1: cross-dataset utility degradation
# ---------------------------------------------------------------------------

def build_utility(results, datasets, ks):
    rows = []
    for dataset in datasets:
        noise = load_noise_query(results, dataset)
        metrics = load_noise_metrics(results, dataset)
        ns = sigma_col(noise)
        ms = sigma_col(metrics)

        for sigma, sub in noise.groupby(ns):
            row = {
                "dataset": dataset,
                "dataset_display": name(dataset),
                "sigma": float(sigma),
            }

            for k in ks:
                pf = p_fail_col(sub, k)
                cs = clean_success_col(sub, k)
                clean = sub[sub[cs].astype(bool)]
                row[f"p_fail_at_{k}"] = float(clean[pf].mean())
                row[f"n_clean_success_at_{k}"] = int(clean[query_col(clean)].nunique())

            mr = metrics[np.isclose(metrics[ms], float(sigma))]
            if len(mr) == 1:
                mr = mr.iloc[0]
                for col in ["mean_hit_at_10", "mean_ndcg_at_10", "mean_mrr_at_10", "mean_mrr"]:
                    if col in metrics.columns:
                        row[col] = float(mr[col])

            rows.append(row)

    return pd.DataFrame(rows).sort_values(["dataset", "sigma"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Table 2: theory generalization
# ---------------------------------------------------------------------------

def build_theory(results, datasets, ks):
    rows = []
    for dataset in datasets:
        merged = merge_geometry_noise(
            load_geometry(results, dataset),
            load_noise_query(results, dataset),
        )

        for k in ks:
            boundary = p_boundary_col(merged, k)
            fail = p_fail_col(merged, k)
            cs = clean_success_col(merged, k)
            clean = merged[merged[cs].astype(bool)].copy()

            for sigma, sub in clean.groupby("sigma"):
                mean_b = float(sub[boundary].mean())
                mean_f = float(sub[fail].mean())
                rows.append({
                    "dataset": dataset,
                    "dataset_display": name(dataset),
                    "k": k,
                    "sigma": float(sigma),
                    "n_queries": int(sub["query_id"].nunique()),
                    "mean_p_boundary": mean_b,
                    "mean_p_fail": mean_f,
                    "calibration_gap_fail_minus_boundary": mean_f - mean_b,
                    "spearman_boundary_vs_failure": safe_spearman(sub[boundary], sub[fail]),
                })

    return pd.DataFrame(rows).sort_values(["dataset", "k", "sigma"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Tables 3/4: Phase 5 model comparison and density added value
# ---------------------------------------------------------------------------

def build_model_comparison(phase5, datasets, ks, density_c):
    rows = []
    for dataset in datasets:
        for k in ks:
            path = find_phase5_csv(phase5, dataset, k, "model_comparison")
            df = pd.read_csv(path)
            sub = df[(df["cohort"] == "all_clean") & (df["density_c"] == density_c)]
            if sub.empty:
                raise ValueError(f"No all_clean c={density_c} rows in {path}")

            row = {
                "dataset": dataset,
                "dataset_display": name(dataset),
                "k": k,
                "density_c": density_c,
                "source_file": str(path),
            }
            for model in MODELS:
                m = sub[sub["model"] == model]
                if len(m) != 1:
                    continue
                r = m.iloc[0]
                row[f"logloss_{model}"] = float(r["logloss_per_trial"])
                if "auc_trial" in m.columns:
                    row[f"auc_trial_{model}"] = float(r["auc_trial"])
                if "brier_vs_p_fail" in m.columns:
                    row[f"brier_{model}"] = float(r["brier_vs_p_fail"])

            rows.append(row)

    return pd.DataFrame(rows).sort_values(["dataset", "k"]).reset_index(drop=True)


def build_density_gain(phase5, datasets, ks, density_c):
    rows = []
    for dataset in datasets:
        for k in ks:
            path = find_phase5_csv(phase5, dataset, k, "density_added_value")
            df = pd.read_csv(path)
            sub = df[
                (df["cohort"] == "all_clean")
                & (df["density_c"] == density_c)
                & (df["base_model"] == "margin_sigma")
                & (df["full_model"] == "margin_density_sigma")
            ]
            if len(sub) != 1:
                raise ValueError(
                    f"Expected one controlled density row for {dataset} k={k}; found {len(sub)}"
                )
            r = sub.iloc[0]
            rows.append({
                "dataset": dataset,
                "dataset_display": name(dataset),
                "k": k,
                "density_c": density_c,
                "oof_logloss_base": float(r["oof_logloss_base"]),
                "oof_logloss_full": float(r["oof_logloss_full"]),
                "relative_gain_pct": float(r["relative_gain_pct"]),
                "gain_ci_low": float(r["gain_ci_low"]) if "gain_ci_low" in df.columns else np.nan,
                "gain_ci_high": float(r["gain_ci_high"]) if "gain_ci_high" in df.columns else np.nan,
                "oof_auc_trial_base": float(r["oof_auc_trial_base"]) if "oof_auc_trial_base" in df.columns else np.nan,
                "oof_auc_trial_full": float(r["oof_auc_trial_full"]) if "oof_auc_trial_full" in df.columns else np.nan,
                "source_file": str(path),
            })

    return pd.DataFrame(rows).sort_values(["dataset", "k"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Table 5: relevance redundancy
# ---------------------------------------------------------------------------

def load_relevant_counts(root, dataset):
    path = require(root / "data" / dataset / "qrels" / "test.tsv")
    qrels = pd.read_csv(path, sep="\t")
    qid = first_col(qrels, ["query-id", "query_id", "qid"])
    score = first_col(qrels, ["score", "relevance", "rel"])
    if qid is None:
        raise KeyError(f"No query id column in {path}")
    if score is not None:
        qrels = qrels[qrels[score] > 0]

    counts = qrels.groupby(qid).size().rename("num_relevant_docs").reset_index()
    counts = counts.rename(columns={qid: "query_id"})
    counts["query_id"] = counts["query_id"].astype(str)
    return counts


def bucket_relevance(n):
    if n <= 1:
        return "1"
    if n <= 5:
        return "2-5"
    if n <= 10:
        return "6-10"
    return ">10"


def build_relevance_redundancy(root, results, datasets, primary_k):
    """Analyze whether having more relevant documents is associated with lower failure.

    Phase 3 outputs may already contain a relevance-count column.  If so, use it
    directly.  Otherwise derive the count from qrels.  This avoids pandas creating
    ``num_relevant_docs_x`` / ``num_relevant_docs_y`` during a duplicate merge.
    """
    rows = []
    for dataset in datasets:
        noise = load_noise_query(results, dataset)
        qid = query_col(noise)
        sig = sigma_col(noise)
        pf = p_fail_col(noise, primary_k)
        cs = clean_success_col(noise, primary_k)

        n = noise.rename(columns={qid: "query_id", sig: "sigma"}).copy()
        n["query_id"] = n["query_id"].astype(str)

        # Prefer an existing relevance-count column from Phase 3 when available.
        rel_candidates = [
            "num_relevant_docs",
            "n_relevant_docs",
            "num_relevant",
            "relevant_doc_count",
        ]
        rel_col = next((c for c in rel_candidates if c in n.columns), None)

        if rel_col is not None:
            if rel_col != "num_relevant_docs":
                n = n.rename(columns={rel_col: "num_relevant_docs"})
        else:
            counts = load_relevant_counts(root, dataset)
            n = n.merge(
                counts,
                on="query_id",
                how="left",
                validate="many_to_one",
            )

        # Defensive fallback in case an older file already produced merge suffixes.
        if "num_relevant_docs" not in n.columns:
            suffixed = [
                c for c in ["num_relevant_docs_x", "num_relevant_docs_y"]
                if c in n.columns
            ]
            if suffixed:
                n["num_relevant_docs"] = n[suffixed].bfill(axis=1).iloc[:, 0]
            else:
                raise KeyError(
                    f"{dataset}: could not obtain num_relevant_docs. "
                    f"Available columns: {list(n.columns)}"
                )

        missing = int(n["num_relevant_docs"].isna().sum())
        if missing:
            print(
                f"WARNING: {dataset}: {missing} query/sigma rows have no "
                "relevance count; excluding them from redundancy analysis."
            )

        n = n.dropna(subset=["num_relevant_docs"])
        n = n[n[cs].astype(bool)].copy()
        n["num_relevant_docs"] = n["num_relevant_docs"].astype(int)
        n["relevance_bucket"] = n["num_relevant_docs"].map(bucket_relevance)

        for (sigma, bucket), sub in n.groupby(
            ["sigma", "relevance_bucket"], observed=True
        ):
            rows.append({
                "dataset": dataset,
                "dataset_display": name(dataset),
                "k": primary_k,
                "sigma": float(sigma),
                "relevance_bucket": bucket,
                "n_queries": int(sub["query_id"].nunique()),
                "mean_num_relevant_docs": float(sub["num_relevant_docs"].mean()),
                "mean_p_fail": float(sub[pf].mean()),
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        order = pd.CategoricalDtype(["1", "2-5", "6-10", ">10"], ordered=True)
        out["relevance_bucket"] = out["relevance_bucket"].astype(order)
        out = out.sort_values(["dataset", "sigma", "relevance_bucket"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_failure(utility, datasets, ks, outdir):
    for k in ks:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        for dataset in datasets:
            sub = utility[utility["dataset"] == dataset].sort_values("sigma")
            ax.plot(sub["sigma"], sub[f"p_fail_at_{k}"], marker="o", label=name(dataset))
        ax.set_xlabel("Gaussian noise sigma")
        ax.set_ylabel(f"Mean failure probability @ {k}")
        ax.set_title(f"Cross-dataset retrieval failure vs noise (k={k})")
        ax.grid(True, alpha=0.25)
        ax.legend()
        save_fig(fig, outdir / f"failure_vs_sigma_k{k}.png")


def plot_theory(theory, datasets, primary_k, outdir):
    for dataset in datasets:
        sub = theory[(theory["dataset"] == dataset) & (theory["k"] == primary_k)].sort_values("sigma")
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.plot(sub["sigma"], sub["mean_p_fail"], marker="o", label="Empirical P_fail")
        ax.plot(sub["sigma"], sub["mean_p_boundary"], marker="o", label="Boundary theory")
        ax.set_xlabel("Gaussian noise sigma")
        ax.set_ylabel("Mean probability")
        ax.set_title(f"{name(dataset)}: theory vs empirical failure (k={primary_k})")
        ax.grid(True, alpha=0.25)
        ax.legend()
        save_fig(fig, outdir / f"theory_vs_empirical_{dataset}_k{primary_k}.png")


def plot_model_logloss(model_df, datasets, ks, outdir):
    selected = [
        ("margin", "Margin"),
        ("margin_sigma", "Margin + sigma"),
        ("margin_density_sigma", "Full"),
    ]
    rows, labels = [], []
    for dataset in datasets:
        for k in ks:
            sub = model_df[(model_df["dataset"] == dataset) & (model_df["k"] == k)]
            if len(sub) == 1:
                rows.append(sub.iloc[0])
                labels.append(f"{name(dataset)}\nk={k}")

    x = np.arange(len(rows), dtype=float)
    width = 0.24
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    for i, (model, label) in enumerate(selected):
        vals = [r.get(f"logloss_{model}", np.nan) for r in rows]
        ax.bar(x + (i - 1) * width, vals, width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("OOF log-loss per trial (lower is better)")
    ax.set_title("Cross-dataset robustness prediction")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    save_fig(fig, outdir / "model_logloss_comparison.png")


def plot_density_heatmap(gain_df, datasets, ks, outdir):
    matrix = np.full((len(datasets), len(ks)), np.nan)
    for i, dataset in enumerate(datasets):
        for j, k in enumerate(ks):
            sub = gain_df[(gain_df["dataset"] == dataset) & (gain_df["k"] == k)]
            if len(sub) == 1:
                matrix[i, j] = float(sub.iloc[0]["relative_gain_pct"])

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    image = ax.imshow(matrix, aspect="auto")
    ax.set_xticks(np.arange(len(ks)))
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels([name(d) for d in datasets])
    for i in range(len(datasets)):
        for j in range(len(ks)):
            value = matrix[i, j]
            ax.text(j, i, "NA" if np.isnan(value) else f"{value:.2f}%", ha="center", va="center")
    ax.set_title("Density added value beyond margin + sigma")
    fig.colorbar(image, ax=ax, label="Relative OOF log-loss gain (%)")
    save_fig(fig, outdir / "density_gain_heatmap.png")


def plot_redundancy(df, datasets, outdir):
    buckets = ["1", "2-5", "6-10", ">10"]
    for dataset in datasets:
        ds = df[df["dataset"] == dataset]
        if ds.empty:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        for target_sigma in RELEVANCE_SIGMAS:
            sub = ds[np.isclose(ds["sigma"], target_sigma)].copy()
            if sub.empty:
                continue
            sub["relevance_bucket"] = pd.Categorical(
                sub["relevance_bucket"].astype(str), categories=buckets, ordered=True
            )
            sub = sub.sort_values("relevance_bucket")
            ax.plot(
                sub["relevance_bucket"].astype(str),
                sub["mean_p_fail"],
                marker="o",
                label=f"sigma={target_sigma:g}",
            )
        ax.set_xlabel("Number of relevant documents per query")
        ax.set_ylabel("Mean failure probability @ 10")
        ax.set_title(f"{name(dataset)}: relevance redundancy vs failure")
        ax.grid(True, alpha=0.25)
        ax.legend()
        save_fig(fig, outdir / f"relevance_redundancy_{dataset}.png")


def main():
    args = parse_args()
    root = project_root(args)
    datasets = [d.lower() for d in args.datasets]
    ks = list(args.ks)

    results = root / "results"
    phase5 = results / "phase5"
    out_results = results / "phase6"
    out_plots = root / "plots" / "phase6"
    out_results.mkdir(parents=True, exist_ok=True)
    out_plots.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Phase 6 — Cross-dataset / cross-k generalization")
    print("=" * 72)
    print(f"Project root: {root}")
    print(f"Datasets: {datasets}")
    print(f"k values: {ks}")
    print(f"Main cohort: all_clean")
    print(f"Density c: {args.density_c}")

    print("\n[1/5] Cross-dataset utility...")
    utility = build_utility(results, datasets, ks)
    utility.to_csv(out_results / "cross_dataset_utility.csv", index=False)
    plot_failure(utility, datasets, ks, out_plots)

    print("[2/5] Theory generalization...")
    theory = build_theory(results, datasets, ks)
    theory.to_csv(out_results / "theory_generalization.csv", index=False)
    plot_theory(theory, datasets, args.primary_k, out_plots)

    print("[3/5] Phase 5 model comparison...")
    model_df = build_model_comparison(phase5, datasets, ks, args.density_c)
    model_df.to_csv(out_results / "model_comparison.csv", index=False)
    plot_model_logloss(model_df, datasets, ks, out_plots)

    print("[4/5] Density added value...")
    gain_df = build_density_gain(phase5, datasets, ks, args.density_c)
    gain_df.to_csv(out_results / "density_added_value.csv", index=False)
    plot_density_heatmap(gain_df, datasets, ks, out_plots)

    print("[5/5] Relevance redundancy...")
    redundancy = build_relevance_redundancy(root, results, datasets, args.primary_k)
    redundancy.to_csv(out_results / "relevance_redundancy.csv", index=False)
    plot_redundancy(redundancy, datasets, out_plots)

    print("\nTop-10 failure at largest sigma:")
    for dataset in datasets:
        sub = utility[utility["dataset"] == dataset].sort_values("sigma")
        r = sub.iloc[-1]
        print(f"  {name(dataset):10s} sigma={r['sigma']:.4f}  P_fail={r[f'p_fail_at_{args.primary_k}']:.4f}")

    print("\nControlled density gain: margin+sigma -> full")
    for _, r in gain_df.iterrows():
        print(
            f"  {name(r['dataset']):10s} k={int(r['k']):2d}: "
            f"{r['relative_gain_pct']:+.3f}% "
            f"({r['oof_logloss_base']:.4f} -> {r['oof_logloss_full']:.4f})"
        )

    print("\nSaved tables:")
    for path in sorted(out_results.glob("*.csv")):
        print(f"  {path.relative_to(root)}")

    print("\nSaved plots:")
    for path in sorted(out_plots.glob("*.png")):
        print(f"  {path.relative_to(root)}")

    print("\nPhase 6 complete.")


if __name__ == "__main__":
    main()
