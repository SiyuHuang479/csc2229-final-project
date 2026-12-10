# Which Queries Break? Query-Level Retrieval Robustness Under Gaussian Embedding Noise

CSC2229 final project code.

We add isotropic Gaussian noise to stored document embeddings and study which queries keep at least one relevant document in the Top-k and which ones break. We characterize each query by its clean retrieval geometry (normalized margin and competitive density). We compare an analytical boundary-crossing model with Monte Carlo failure rates and measure privacy with Vec2Text reconstruction and Gaussian differential privacy.

- Embedding model: `sentence-transformers/gtr-t5-base` (768-dim, L2-normalized)
- Datasets (BEIR): SciFact, NFCorpus, FiQA
- Noise levels: σ ∈ {0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05}
- 500 Monte Carlo trials per query and σ, k ∈ {5, 10, 20}

Shared settings (σ grid, k values, density constants, trials, seed) live in `src/experiment_config.py`.

## Setup

Use Python 3.11 or 3.12. The pinned versions do not build on newer Python.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements-lock.txt
```

Phase 4 (Vec2Text) uses a separate environment with one extra dependency:

```bash
uv venv --python 3.12 .venv-phase4
source .venv-phase4/bin/activate
uv pip install -r requirements-lock.txt
uv pip install -r requirements-phase4.txt
```

Keep `transformers` at the pinned version, because newer releases break Vec2Text. Phase 4 is much faster on a GPU.

`data/` and `cache/` are not tracked. Phase 1 downloads the BEIR dataset and writes the embeddings and similarity matrix to `cache/`.

## Running the pipeline

Run every command from the repository root.

### Per dataset (Phases 1, 2, 3 and 5)

NFCorpus and FiQA have end-to-end scripts:

```bash
bash run_nfcorpus_pipeline.sh
bash run_fiqa_pipeline.sh
```

For SciFact, or to run steps by hand, replace `scifact` with any dataset name:

```bash
python src/phase1_baseline.py --dataset scifact               # 1A: GTR embeddings
python src/phase1_retrieval.py --dataset scifact              # 1B: clean retrieval and metrics
python src/phase2_geometry.py --dataset scifact               # margin, density, boundary theory
python src/phase3_noise.py --dataset scifact                  # Monte Carlo noise trials
python src/phase5_robustness_prediction.py --dataset scifact --k 10   # repeat for k = 5 and 20
```

`src/phase3_simple_plots.py` makes the Phase 3 summary plots.

### Phase 4: privacy (SciFact only)

In the Phase 4 environment, in this order:

```bash
python src/phase4_length_audit.py              # document length audit
python src/phase4_clean_length_sensitivity.py  # builds the fixed 40-document, length-stratified cohort
python src/phase4_vec2text_eval.py             # Vec2Text reconstruction at every σ
python src/phase4_dp_accounting.py             # analytic Gaussian DP, Δ2 = 2, δ = 1e-5
python src/phase4_tradeoff_analysis.py         # joins utility, privacy and ε
```

`src/phase4_vec2text_smoke.py` is an optional quick check that Vec2Text runs.

### Phase 6: cross-dataset generalization

After Phases 1 to 5 have run for all three datasets:

```bash
python src/phase6_generalization_analysis.py
```

### Presentation figures

The `*_plot.py` scripts in `src/` (Phases 3 to 6) redraw the slide figures from saved results. Each one runs as `python src/<script>.py`.

## Where the report's numbers come from

| Report item | File |
|---|---|
| Table 1 (dataset sizes, clean-success counts) | `results/*_clean_metrics_gtr_st.json`, `results/phase6/cross_dataset_utility.csv`, `results/phase6/relevance_redundancy.csv` |
| Table 2, Figure 2 (privacy–utility) | `results/phase4/tradeoff/privacy_utility_summary.csv`, `results/phase4/dp/dp_accounting.csv` |
| Section 5.2 (margin groups) | `results/phase3_analysis/normalized_margin_bins.csv` |
| Figure 3, Section 5.3 (boundary theory, SciFact) | `results/phase3_analysis/theory_vs_empirical_summary.csv` |
| Table 3 (log loss at k = 10) | `results/phase6/model_comparison.csv` |
| Table 4 (clean Hit@10, failure at σ = 0.05) | `results/phase6/cross_dataset_utility.csv` |
| Table 5 (margin share, density gain, bootstrap CIs) | `results/phase6/model_comparison.csv`, `results/phase6/density_added_value.csv` |
| Section 5.5 (theory on other datasets) | `results/phase6/theory_generalization.csv` |
| Section 5.5 (relevance redundancy) | `results/phase6/relevance_redundancy.csv` |

Per-dataset, per-k prediction outputs are in `results/phase5/<dataset>/k<k>/`. The SciFact k = 10 outputs sit directly in `results/phase5/`. Files ending in `_pre_k20` and `results/scifact_clean_metrics.json` are earlier versions kept for reference. The `_gtr_st` files are current.

## Repository layout

```text
src/        pipeline scripts, one prefix per phase, plus experiment_config.py
results/    CSV and JSON outputs by phase
plots/      figures by phase
run_*.sh    end-to-end scripts for NFCorpus and FiQA
```

`PROJECT_STATUS.md` and `CATCHUP.md` are working notes written during development and may describe earlier stages of the project.
