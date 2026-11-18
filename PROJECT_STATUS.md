# CSC2229 Final Project — Current Project Status

## Project Overview

This project studies the privacy–utility trade-off of adding Gaussian noise to stored text embeddings.

The main research question is:

> What queries keep their retrieval quality when Gaussian noise is added to stored embeddings, and which queries break?

The current retrieval setup is:

- **Embedding model:** `sentence-transformers/gtr-t5-base`
- **Dataset:** SciFact
- **Clean retrieval:** exact cosine similarity on L2-normalized embeddings
- **Noisy retrieval model:** Gaussian noise on stored document embeddings only; clean query; no post-noise re-normalization
- **Primary robustness cutoff:** Top-10
- **Current stage:** Phases 1–3 complete; Phases 4 and 5 are next and can proceed in parallel

---

# 1. Current Progress

## Phase 1A — Dataset + Embedding Generation ✅

Completed:

- Loaded the SciFact dataset using BEIR.
- Loaded the official `sentence-transformers/gtr-t5-base` model.
- Verified the complete SentenceTransformer architecture:

```text
Transformer (T5EncoderModel)
    ↓
Mean Pooling
    ↓
Dense layer (768 → 768)
    ↓
L2 Normalize
```

- Encoded all SciFact queries and documents.
- Generated normalized 768-dimensional embeddings.
- Cached the embeddings locally for later experiments.

SciFact dataset size:

```text
Queries:    300
Documents:  5183
Qrels:      300
```

Generated embedding shapes:

```text
Query embeddings:    (300, 768)
Document embeddings: (5183, 768)
```

The embeddings are L2-normalized:

```text
||q||₂ = 1
||d||₂ = 1
```

Therefore clean cosine similarity can be computed directly as:

```text
similarity(q, d) = qᵀd
```

---

## Phase 1B — Clean Retrieval Baseline ✅

Completed:

- Loaded the cached GTR embeddings.
- Computed exact cosine similarity between every query and every document.
- Generated the full query-document similarity matrix.
- Ranked all 5,183 documents for every query.
- Evaluated clean retrieval performance using SciFact qrels.
- Saved system-level and per-query retrieval results.

Canonical clean SciFact baseline:

| Metric | Result |
|---|---:|
| Recall@1 | 0.4565 |
| Recall@5 | 0.6468 |
| Recall@10 | 0.7243 |
| Hit@1 | 0.4833 |
| Hit@5 | 0.6667 |
| Hit@10 | 0.7400 |
| MRR | 0.5726 |
| MRR@10 | 0.5664 |
| NDCG@10 | 0.5974 |

Clean Top-k success cohorts:

```text
clean_success@1:  145 / 300
clean_success@5:  200 / 300
clean_success@10: 222 / 300
```

The 222 clean Top-10 successes are the main cohort for later noise-induced failure analysis.

---

# 2. Current Repository Structure

```text
csc2229-project/
│
├── src/
│   ├── experiment_config.py
│   ├── phase1_baseline.py
│   ├── phase1_retrieval.py
│   ├── phase2_geometry.py
│   ├── phase3_noise.py
│   └── phase3_simple_plots.py
│
├── data/
│   └── scifact/
│
├── cache/
│   ├── scifact_query_gtr_st.npy
│   ├── scifact_doc_gtr_st.npy
│   ├── scifact_query_ids.npy
│   ├── scifact_doc_ids.npy
│   ├── scifact_similarity_matrix_gtr_st.npy
│   └── scifact_rankings_gtr_st.npy
│
├── results/
│   ├── scifact_clean_metrics_gtr_st.json
│   ├── scifact_query_retrieval_gtr_st.csv
│   ├── scifact_query_geometry.csv
│   ├── scifact_noise_query.csv
│   ├── scifact_noise_metrics.csv
│   └── phase3_simple/
│       ├── merged_phase3_for_plotting.csv
│       ├── sigma_summary_all_clean.csv
│       ├── sigma_summary_single_relevant.csv
│       └── sigma_summary_multi_relevant.csv
│
├── plots/
│   └── phase3_simple/
│       ├── hit_at_10_vs_sigma.png
│       ├── ndcg_at_10_vs_sigma.png
│       ├── fail_clean_cohort_at_10_vs_sigma.png
│       ├── theory_vs_empirical_mean_all_clean.png
│       ├── theory_vs_empirical_mean_single_relevant.png
│       ├── theory_error_vs_sigma_all_clean.png
│       ├── theory_error_vs_sigma_single_relevant.png
│       ├── density_vs_sigma_single_relevant.png
│       └── single_vs_multi_empirical_failure.png
│
├── requirements-lock.txt
├── .gitignore
└── PROJECT_STATUS.md
```

`data/`, `cache/`, and `.venv/` should remain local and should not be committed to GitHub.

---

# 3. File Responsibilities

## `src/experiment_config.py`

Purpose:

> Store shared experiment configuration used by Phase 2 and Phase 3.

Important shared settings include:

```text
DATASET_NAME
TOP_K_VALUES
PRIMARY_K
SIGMAS
DENSITY_C_VALUES
NUM_TRIALS
TRIAL_BATCH_SIZE
RANDOM_SEED
```

Current Gaussian sigma grid:

```text
[
    0.0025,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
]
```

Phase 2 and Phase 3 import the same sigma grid from this file so the analytical and empirical experiments cannot silently drift apart.

Current final Monte Carlo setting:

```text
NUM_TRIALS = 500
```

---

## `src/phase1_baseline.py`

Purpose:

> Convert SciFact text into canonical GTR-base embeddings.

Main responsibilities:

1. Load SciFact.
2. Load `sentence-transformers/gtr-t5-base`.
3. Combine each document title and body text.
4. Encode all queries.
5. Encode all documents.
6. L2-normalize the embeddings.
7. Save embeddings and ID mappings.

Main outputs:

```text
cache/scifact_query_gtr_st.npy
cache/scifact_doc_gtr_st.npy
cache/scifact_query_ids.npy
cache/scifact_doc_ids.npy
```

This file normally only needs to be rerun if the embedding model, dataset, preprocessing, or embedding cache changes.

---

## `src/phase1_retrieval.py`

Purpose:

> Run the clean dense retrieval baseline using cached GTR embeddings.

Main responsibilities:

1. Load cached query and document embeddings.
2. Compute the full clean similarity matrix:

```text
Q @ D.T
```

3. Rank documents.
4. Evaluate retrieval with SciFact qrels.
5. Compute Recall@1/5/10, Hit@1/5/10, MRR, MRR@10, and NDCG@10.
6. Save clean retrieval outputs.

Main outputs:

```text
cache/scifact_similarity_matrix_gtr_st.npy
cache/scifact_rankings_gtr_st.npy

results/scifact_clean_metrics_gtr_st.json
results/scifact_query_retrieval_gtr_st.csv
```

---

## `src/phase2_geometry.py`

Purpose:

> Compute clean query geometry and the analytical Gaussian boundary model without additional model inference.

It reads:

```text
cache/scifact_similarity_matrix_gtr_st.npy
cache/scifact_query_ids.npy
cache/scifact_doc_ids.npy
data/scifact/qrels/test.tsv
```

and writes:

```text
results/scifact_query_geometry.csv
```

Current output size:

```text
300 queries × 10 sigma values = 3000 rows
```

Important output columns:

```text
query_id
sigma

num_relevant_docs
best_relevant_rank
best_relevant_score

clean_success_at_1
clean_success_at_5
clean_success_at_10

margin_1
margin_5
margin_10

normalized_margin_1
normalized_margin_5
normalized_margin_10

density_c1
density_c2
density_c3

p_boundary_1
p_boundary_5
p_boundary_10

expected_overtakes
```

---

## `src/phase3_noise.py`

Purpose:

> Empirically measure noisy retrieval performance using repeated Gaussian perturbation.

The final experiment uses:

```text
10 sigma values
500 Monte Carlo trials per query × sigma
300 SciFact queries
```

The Phase 3 noise model exactly matches the Phase 2 analytical assumptions:

```text
stored document embeddings: add N(0, σ²I)
query embedding: clean
post-noise normalization: none
```

For a fixed unit-norm query:

```text
qᵀ(d + ε) = qᵀd + qᵀε
qᵀε ~ N(0, σ²)
```

Therefore the implementation efficiently samples score noise directly:

```text
noisy_score = clean_score + N(0, σ²)
```

instead of repeatedly constructing 768-dimensional noisy embeddings.

Empirical Top-k failure is defined as:

```text
fail@k = no relevant document remains in Top-k
```

Main outputs:

```text
results/scifact_noise_query.csv
results/scifact_noise_metrics.csv
```

---

## `src/phase3_simple_plots.py`

Purpose:

> Generate lightweight curves and helper summary tables for inspecting the Phase 3 outcome.

This script intentionally does **not** automatically write research conclusions.

It produces sigma-based curves and simple aggregated CSVs that can later support manual analysis and report writing.

Main plot outputs:

```text
plots/phase3_simple/
```

Main table outputs:

```text
results/phase3_simple/
```

---

# 4. Cache Files

## `cache/scifact_query_gtr_st.npy`

Shape:

```text
(300, 768)
```

Contains normalized GTR embeddings for SciFact queries.

---

## `cache/scifact_doc_gtr_st.npy`

Shape:

```text
(5183, 768)
```

Contains normalized GTR embeddings for SciFact documents.

---

## `cache/scifact_query_ids.npy`

Maps query embedding rows to SciFact query IDs.

---

## `cache/scifact_doc_ids.npy`

Maps document embedding rows to SciFact document IDs.

---

## `cache/scifact_similarity_matrix_gtr_st.npy`

Shape:

```text
(300, 5183)
```

Contains every clean query-document similarity score.

This is the main cached input for Phase 2 and Phase 3.

---

## `cache/scifact_rankings_gtr_st.npy`

Shape:

```text
(300, 5183)
```

Contains the complete clean document ranking for every query.

---

# 5. Result Files

## `results/scifact_clean_metrics_gtr_st.json`

Canonical clean system-level retrieval metrics.

---

## `results/scifact_query_retrieval_gtr_st.csv`

Canonical per-query clean retrieval information.

Important fields include:

```text
query_id
query_text
num_relevant_docs

best_relevant_doc_id
best_relevant_rank
best_relevant_score

strongest_irrelevant_doc_id
strongest_irrelevant_rank
strongest_irrelevant_score

clean_top1_margin

recall_at_1
recall_at_5
recall_at_10

hit_at_1
hit_at_5
hit_at_10

reciprocal_rank
reciprocal_rank_at_10
ndcg_at_10

relevant_doc_ids
relevant_doc_ranks
relevant_doc_scores
```

---

## `results/scifact_query_geometry.csv`

Canonical Phase 2 query-geometry output.

One row per:

```text
query × sigma
```

Current shape:

```text
3000 rows
```

This file contains the analytical signals later compared with empirical noisy retrieval.

---

## `results/scifact_noise_query.csv`

Canonical Phase 3 query-level Monte Carlo output.

One row per:

```text
query × sigma
```

Current shape:

```text
3000 rows
```

Important fields include:

```text
query_id
sigma
num_trials
num_relevant_docs

clean_success_at_1 / 5 / 10
p_fail_at_1 / 5 / 10

mean_recall_at_1 / 5 / 10
mean_hit_at_1 / 5 / 10

mean_best_relevant_rank
mean_mrr_at_10
mean_ndcg_at_10
```

---

## `results/scifact_noise_metrics.csv`

Canonical Phase 3 system-level utility results.

One row per sigma.

Important fields include:

```text
sigma
num_trials
num_queries

mean_recall_at_1 / 5 / 10
mean_hit_at_1 / 5 / 10

mean_mrr_at_10
mean_ndcg_at_10

mean_p_fail_clean_cohort_at_1 / 5 / 10
num_clean_success_at_1 / 5 / 10
```

---

# 6. Important Margin Interpretation

For each query:

```text
s_r = score of the best relevant document
c_k = score of the k-th strongest irrelevant competitor
```

The signed Top-k boundary margin is:

```text
M_k = s_r - c_k
```

Therefore:

```text
M_k > 0
```

means the best relevant document is above that Top-k irrelevant boundary.

A negative margin is valid and should not be replaced by its absolute value.

Phase 2 uses:

```text
M_1
M_5
M_10
```

The normalized margin is:

```text
M_k / σ
```

which measures the clean boundary separation relative to the Gaussian noise scale.

---

# 7. Phase 2 — Query Geometry + Analytical Model ✅

Phase 2 is now frozen.

## Clean Success Cohorts

```text
clean_success@1:  145 / 300
clean_success@5:  200 / 300
clean_success@10: 222 / 300
```

These match the Phase 1 clean Hit@k values.

For Top-10, the main noise-induced failure cohort is:

```text
clean_success_at_10 == 1
```

because a query that already fails clean Top-10 cannot meaningfully be described as "broken by noise."

---

## Noise-Aware Competitive Density

Current definition:

```text
D_σ(c) = #{j : |s_r - s_j| < cσ}
```

where `j` ranges over irrelevant competitors.

Current values:

```text
c ∈ {1, 2, 3}
```

with:

```text
c = 2
```

as the main density feature.

Unlike the boundary margin, density measures how many irrelevant competitors lie inside a noise-scale neighborhood around the relevant score.

---

## Pairwise Gaussian Boundary Model

For an irrelevant competitor `j`:

```text
m_j = s_r - s_j
```

Under the Phase 2/3 Gaussian noise model:

```text
P_j(overtake)
=
Φ(
    -m_j / (sqrt(2) σ)
)
```

The simple Top-k boundary approximation is:

```text
P_boundary,k
=
Φ(
    -M_k / (sqrt(2) σ)
)
```

This is a first-order analytical approximation based on the Top-k boundary competitor.

It is **not** assumed to equal the full empirical Top-k failure probability at every noise level.

---

## Updated Phase 2 Top-10 Summary

Means over the clean Top-10 success cohort:

| σ | P_boundary,10 | D_σ(c=2) | Expected overtakes |
|---:|---:|---:|---:|
| 0.0025 | 0.0129 | 0.7883 | 1.1585 |
| 0.0050 | 0.0243 | 1.6306 | 1.2660 |
| 0.0075 | 0.0333 | 2.6351 | 1.4524 |
| 0.0100 | 0.0418 | 3.8198 | 1.7511 |
| 0.0150 | 0.0594 | 7.9144 | 2.8711 |
| 0.0200 | 0.0784 | 15.1622 | 5.1193 |
| 0.0250 | 0.0984 | 27.3604 | 9.2026 |
| 0.0300 | 0.1185 | 46.9279 | 15.9642 |
| 0.0400 | 0.1574 | 121.4099 | 40.6165 |
| 0.0500 | 0.1922 | 272.7117 | 83.0562 |

Phase 3 empirically tests how well this analytical picture describes actual noisy retrieval.

---

# 8. Phase 3 — Empirical Gaussian Retrieval ✅

Phase 3 is complete using:

```text
500 Monte Carlo trials
300 queries
10 sigma values
```

Total query-level experiment rows:

```text
3000
```

## Final Top-10 System Results

| σ | Mean Hit@10 | Mean NDCG@10 | Mean P(fail@10), clean cohort |
|---:|---:|---:|---:|
| 0.0025 | 0.7391 | 0.5958 | 0.0125 |
| 0.0050 | 0.7348 | 0.5923 | 0.0242 |
| 0.0075 | 0.7293 | 0.5877 | 0.0340 |
| 0.0100 | 0.7227 | 0.5807 | 0.0456 |
| 0.0150 | 0.7034 | 0.5605 | 0.0725 |
| 0.0200 | 0.6774 | 0.5319 | 0.1076 |
| 0.0250 | 0.6453 | 0.4975 | 0.1502 |
| 0.0300 | 0.6081 | 0.4588 | 0.1988 |
| 0.0400 | 0.5194 | 0.3755 | 0.3160 |
| 0.0500 | 0.4246 | 0.2939 | 0.4403 |

Observed directly from the experiment:

- Retrieval utility decreases smoothly as Gaussian noise increases.
- Clean-success Top-10 failure probability increases smoothly with sigma.
- At low noise, the simple boundary approximation and empirical failure are close.
- At larger noise, empirical failure becomes substantially larger than the single-boundary approximation.
- Multiple-relevant queries appear more robust than single-relevant queries because more than one relevant document can remain in the Top-10.

These are empirical observations from the Phase 3 curves; detailed interpretation and predictive modeling are deferred to later analysis.

---

## Phase 3 Curves

The current lightweight plotting script produces:

```text
plots/phase3_simple/
```

### `hit_at_10_vs_sigma.png`

Shows overall Top-10 retrieval success as Gaussian noise increases.

### `ndcg_at_10_vs_sigma.png`

Shows overall ranking quality as Gaussian noise increases.

### `fail_clean_cohort_at_10_vs_sigma.png`

Shows the probability that a query that was originally a clean Top-10 success becomes a Top-10 failure after perturbation.

### `theory_vs_empirical_mean_all_clean.png`

Shows mean boundary-model prediction and mean empirical failure as functions of sigma over the clean Top-10 success cohort.

### `theory_vs_empirical_mean_single_relevant.png`

Same comparison restricted to single-relevant clean-success queries, which most directly matches the single-best-relevant analytical model.

### `theory_error_vs_sigma_all_clean.png`

Shows:

```text
empirical failure - boundary theory
```

as a function of sigma over all clean-success queries.

### `theory_error_vs_sigma_single_relevant.png`

Same quantity restricted to single-relevant clean-success queries.

### `density_vs_sigma_single_relevant.png`

Shows how the average `density_c2` neighborhood size changes with sigma.

Because the density window itself is proportional to sigma, this curve is mainly descriptive; later query-level analysis should compare density and robustness at fixed sigma.

### `single_vs_multi_empirical_failure.png`

Compares empirical Top-10 failure for single-relevant and multiple-relevant clean-success queries.

---

# 9. Current Interpretation / What Is and Is Not Established

Phase 3 establishes the empirical noisy-retrieval behavior.

The most important current result is:

> Gaussian noise creates a clear retrieval utility trade-off, and the simple boundary-margin model is a useful first-order description but is not a complete high-noise Top-k failure model.

The project is therefore still on the intended research path.

The current analytical role of the boundary model is:

```text
first-order robustness signal / analytical baseline
```

rather than:

```text
perfectly calibrated failure probability at every sigma
```

The next query-level analysis should test whether combining normalized margin and local competitor density improves prediction of empirical failure.

---

# 10. Phase 4 — Privacy Evaluation ⬜ Next

Phase 4 studies the privacy side of the trade-off.

It has two main components.

## Phase 4A — Formal Gaussian Privacy Accounting

Planned tasks:

1. Use the fact that canonical GTR embeddings are unit-normalized.
2. Under replacement adjacency:

```text
||z(x) - z(x')||₂ ≤ 2
```

so the global L2 sensitivity can be bounded by:

```text
Δ₂ ≤ 2
```

3. Fix a delta value, for example:

```text
δ = 1e-5
```

4. Convert each experiment sigma into a formal privacy value `ε` using a Gaussian/RDP accountant.
5. Produce a sigma-to-privacy table/curve.

This part is expected to be relatively lightweight.

---

## Phase 4B — Empirical Embedding Inversion Privacy

Planned tasks:

1. Run a Vec2Text smoke test on clean GTR embeddings.
2. Confirm compatibility with the canonical SentenceTransformer GTR embeddings.
3. Reconstruct text from:
   - clean embeddings
   - noisy embeddings at each sigma
4. Evaluate reconstruction quality using metrics such as:
   - Token F1
   - BLEU
   - Exact Match if useful
5. Plot inversion quality against sigma.

This part is expected to be the heavier part of Phase 4 because model/checkpoint/environment compatibility may require setup and debugging.

A single teammate can own Phase 4 end-to-end.

---

# 11. Phase 5 — Query-Level Robustness Prediction ⬜ Next

Phase 5 can proceed in parallel with Phase 4.

The main goal is to test whether clean query geometry predicts empirical failure.

Current candidate features include:

```text
normalized_margin_10
density_c2
expected_overtakes
```

Main target:

```text
empirical p_fail_at_10
```

Planned comparisons include:

```text
margin only
density only
margin + density
```

Potential analysis:

- logistic regression / probabilistic prediction
- query-level robustness classification
- correlation analysis
- calibration
- cross-validation
- single-relevant main analysis
- multiple-relevant sensitivity analysis

This phase is expected to be mostly tabular modeling and analysis rather than expensive neural model inference.

---



# 13. Canonical Files Going Forward

Canonical Phase 1 files:

```text
cache/scifact_query_gtr_st.npy
cache/scifact_doc_gtr_st.npy
cache/scifact_query_ids.npy
cache/scifact_doc_ids.npy
cache/scifact_similarity_matrix_gtr_st.npy
cache/scifact_rankings_gtr_st.npy

results/scifact_clean_metrics_gtr_st.json
results/scifact_query_retrieval_gtr_st.csv
```

Canonical Phase 2 file:

```text
results/scifact_query_geometry.csv
```

Canonical Phase 3 files:

```text
results/scifact_noise_query.csv
results/scifact_noise_metrics.csv
results/phase3_simple/
plots/phase3_simple/
```

Older files from the earlier manual T5 mean-pooling implementation should not be used.

Examples:

```text
scifact_query_normalized.npy
scifact_doc_normalized.npy
scifact_similarity_matrix.npy
scifact_rankings.npy
```

---

# 14. Environment

The project uses a pinned Python environment to avoid compatibility problems between PyTorch, NumPy, Transformers, Hugging Face, SciPy, and related packages.

The environment should be recorded in:

```text
requirements-lock.txt
```

A teammate should reproduce the environment using the pinned versions rather than installing newest package versions independently.

---

# 15. Git / Collaboration Notes

The following should normally be committed:

```text
src/
results/
plots/
requirements-lock.txt
PROJECT_STATUS.md
.gitignore
```

The following should normally remain local:

```text
data/
cache/
.venv/
```

The embedding cache can be shared separately with collaborators so they do not need to rerun expensive GTR document encoding.

For the current Phase 2 / Phase 3 checkpoint, prefer explicit `git add` paths rather than `git add .` so temporary or deprecated analysis files are not accidentally committed.

---

# 16. Current Status Summary

```text
Phase 1A — Dataset + GTR Embeddings        ✅ Complete
Phase 1B — Clean Retrieval + Metrics       ✅ Complete
Phase 1 Audit / Sanity Check               ✅ Complete

Phase 2 — Query Geometry + Theory           ✅ Complete
Phase 3 — Gaussian Retrieval Experiments   ✅ Complete (500 trials)

Phase 4 — DP + Vec2Text Privacy            ⬅ Next / can run in parallel
Phase 5 — Regression / Prediction          ⬅ Next / can run in parallel

Phase 6 — Privacy–Utility Synthesis         ⬜
```

The Phase 1 baseline, Phase 2 geometry setup, and Phase 3 empirical retrieval experiment are now frozen unless a clear implementation issue is discovered.

The next milestone is to complete the privacy side (Phase 4) and query-level predictive analysis (Phase 5), then combine both sides into the final privacy–utility study.
