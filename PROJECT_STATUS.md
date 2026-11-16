# CSC2229 Final Project — Current Project Status

## Project Overview

This project studies the privacy–utility trade-off of adding Gaussian noise to stored text embeddings.

The main research question is:

> What queries keep their retrieval quality when Gaussian noise is added to stored embeddings, and which queries break?

The current retrieval model is:

- **Embedding model:** `sentence-transformers/gtr-t5-base`
- **Dataset:** SciFact
- **Retrieval method:** exact cosine similarity
- **Current stage:** Phases 1 and 2 complete; Phase 3 is next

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

The embeddings are L2-normalized, so:

```text
||q||₂ = 1
||d||₂ = 1
```

Therefore cosine similarity can be computed directly as:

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
- Saved both overall metrics and per-query retrieval information.

Current clean SciFact baseline:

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

Interpretation:

- `Hit@10 = 0.7400` means 74% of SciFact queries have at least one relevant document in the clean Top-10.
- Out of 300 queries, approximately 222 are clean Top-10 successes.
- These clean-success queries will be the main cohort for later noise-induced failure analysis.

---

# 2. Current Repository Structure

The project currently follows this structure:

```text
csc2229-project/
│
├── src/
│   ├── phase1_baseline.py
│   ├── phase1_retrieval.py
│   └── phase2_geometry.py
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
│   └── scifact_query_geometry.csv
│
├── requirements-lock.txt
├── .gitignore
└── PROJECT_STATUS.md
```

`data/` and `cache/` should remain local and should not be committed to GitHub.

---

# 3. File Responsibilities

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
7. Save the embeddings and ID mappings.

Main outputs:

```text
cache/scifact_query_gtr_st.npy
cache/scifact_doc_gtr_st.npy
cache/scifact_query_ids.npy
cache/scifact_doc_ids.npy
```

This file normally only needs to be rerun if:

- the embedding model changes,
- the dataset changes,
- text preprocessing changes,
- or the embedding cache is deleted.

---

## `src/phase1_retrieval.py`

Purpose:

> Run the clean dense retrieval baseline using cached GTR embeddings.

Main responsibilities:

1. Load cached query and document embeddings.
2. Compute the full cosine-similarity matrix:

```text
Q @ D.T
```

3. Rank all documents for every query.
4. Evaluate retrieval using SciFact qrels.
5. Compute:
   - Recall@1/5/10
   - Hit@1/5/10
   - MRR
   - MRR@10
   - NDCG@10
6. Save query-level retrieval information.

Main outputs:

```text
cache/scifact_similarity_matrix_gtr_st.npy
cache/scifact_rankings_gtr_st.npy

results/scifact_clean_metrics_gtr_st.json
results/scifact_query_retrieval_gtr_st.csv
```

---

# 4. Cache Files

## `cache/scifact_query_gtr_st.npy`

Shape:

```text
(300, 768)
```

Contains the normalized GTR embedding for each SciFact query.

Row `i` corresponds to:

```text
cache/scifact_query_ids.npy[i]
```

---

## `cache/scifact_doc_gtr_st.npy`

Shape:

```text
(5183, 768)
```

Contains the normalized GTR embedding for each SciFact document.

Row `i` corresponds to:

```text
cache/scifact_doc_ids.npy[i]
```

---

## `cache/scifact_query_ids.npy`

Stores the query IDs in the same order as the query embedding matrix.

This is required to map an embedding row back to its original SciFact query.

---

## `cache/scifact_doc_ids.npy`

Stores the document IDs in the same order as the document embedding matrix.

This is required to map retrieval results back to SciFact document IDs and qrels.

---

## `cache/scifact_similarity_matrix_gtr_st.npy`

Shape:

```text
(300, 5183)
```

Contains every clean query-document cosine similarity score.

For example:

```text
similarity_matrix[i, j]
```

is the similarity between query `i` and document `j`.

This file will be important in Phase 2 because query geometry metrics such as margins and competitive density can be computed directly from these scores.

---

## `cache/scifact_rankings_gtr_st.npy`

Shape:

```text
(300, 5183)
```

Contains the complete document ranking for every query.

For each query, document indices are sorted from highest similarity to lowest similarity.

This avoids repeatedly sorting the full corpus in later analysis.

---

# 5. Result Files

## `results/scifact_clean_metrics_gtr_st.json`

Contains system-level clean retrieval metrics.

Example fields:

```text
recall_at_1
recall_at_5
recall_at_10
hit_at_1
hit_at_5
hit_at_10
mrr
mrr_at_10
ndcg_at_10
```

This is the canonical clean baseline used for comparison with noisy retrieval later.

---

## `results/scifact_query_retrieval_gtr_st.csv`

Contains per-query retrieval information.

Important columns include:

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

This file is the bridge between Phase 1 and Phase 2.

---

# 6. Important Margin Interpretation

The current Phase 1 CSV stores:

```text
clean_top1_margin
```

defined as:

```text
M₁ = best relevant score - strongest irrelevant score
```

A negative Top-1 margin is not an error.

For example:

```text
M₁ < 0
```

means that at least one irrelevant document is ranked above the best relevant document.

A query may therefore have:

```text
M₁ < 0
```

while still being a successful Top-10 query.

Phase 2 extends the margin definition to:

```text
M₁
M₅
M₁₀
```

where:

```text
M_k = s_r - c_k
```

- `s_r` = score of the best relevant document
- `c_k` = score of the k-th strongest irrelevant competitor

The margins must remain signed.

Do **not** take their absolute value.

---

# 7. Phase 2 — Query Geometry + Analytical Model ✅

Phase 2 studies query geometry and constructs the analytical failure model.

## Implementation

Script:

```text
src/phase2_geometry.py
```

It reads the cached clean similarity matrix and the SciFact qrels (no model calls, runs in seconds) and writes one row per query × σ:

```text
results/scifact_query_geometry.csv     (300 queries × 5 sigmas = 1500 rows)
```

Columns:

```text
query_id
sigma

num_relevant_docs
best_relevant_rank
best_relevant_score

clean_success_at_1 / 5 / 10
margin_1 / 5 / 10
normalized_margin_1 / 5 / 10
density_c1 / c2 / c3
p_boundary_1 / 5 / 10
expected_overtakes
```

`expected_overtakes` is the sum of the pairwise overtake probabilities over all irrelevant competitors, i.e. the expected number of irrelevant documents ranked above the best relevant document under noise.

## Open items

- **The σ grid is a placeholder.** The script currently uses:

```text
SIGMAS = [0.005, 0.01, 0.02, 0.05, 0.1]
```

  Phase 3 must use the same grid. If it changes, edit `SIGMAS` at the top of the script and rerun.

- **Noise model assumption.** The formulas assume independent `N(0, σ²I)` noise on each stored document embedding, a clean unit-norm query, and no re-normalization of noisy documents. Each score then receives independent `N(0, σ²)` noise. Phase 3 should either match this or the formulas need adjusting.

## Results

Clean success cohorts (match Phase 1 `hit_at_k` exactly):

```text
clean_success@1:  145 / 300
clean_success@5:  200 / 300
clean_success@10: 222 / 300
```

Means over the `clean_success@10` cohort:

| σ | P_boundary,10 | D_σ (c = 2) | Expected overtakes |
|---|---:|---:|---:|
| 0.005 | 0.0243 | 2.2 | 1.3 |
| 0.01 | 0.0418 | 4.2 | 1.8 |
| 0.02 | 0.0784 | 15.3 | 5.1 |
| 0.05 | 0.1922 | 272.7 | 83.1 |
| 0.1 | 0.3069 | 2477.7 | 485.3 |

Observations:

- The single-competitor boundary approximation underestimates failure at larger σ. At σ = 0.05 it predicts about 19% failure while about 83 irrelevant documents are expected to overtake the best relevant one.
- The transition from mostly robust to mostly broken appears to lie roughly between σ = 0.005 and σ = 0.03, so a denser grid in that range may be more informative.

## Definitions

For each query:

1. Identify the best relevant score:

```text
s_r
```

2. Sort irrelevant competitor scores:

```text
c₁ ≥ c₂ ≥ ...
```

3. Compute signed boundary margins:

```text
M₁  = s_r - c₁
M₅  = s_r - c₅
M₁₀ = s_r - c₁₀
```

4. Save clean success indicators:

```text
clean_success@1
clean_success@5
clean_success@10
```

For the main Top-k noise-induced failure analysis, only queries that were already successful in the clean setting will be treated as eligible failures.

For example, for Top-10:

```text
clean_success@10 = 1
```

is the main robustness cohort.

---

## Normalized Margin

For every planned Gaussian noise level `σ`:

```text
M_k / σ
```

will be computed.

This is the main theoretical signal suggested by the project feedback.

---

## Noise-Aware Competitive Density

Define:

```text
D_σ = #{j : s_r - s_j < cσ}
```

where `j` ranges over irrelevant competitors.

Initial setting:

```text
c = 2
```

Sensitivity analysis:

```text
c ∈ {1, 2, 3}
```

---

## Pairwise Gaussian Failure Model

For competitor `j`:

```text
m_j = s_r - s_j
```

Under independent Gaussian perturbation of document embeddings:

```text
P_j(overtake)
=
Φ(
    -m_j / (sqrt(2) σ)
)
```

For a simple Top-k boundary approximation:

```text
P_boundary,k
=
Φ(
    -M_k / (sqrt(2) σ)
)
```

This is an analytical approximation, not the final empirical Top-k failure probability.

The empirical probability will be measured later using repeated Gaussian-noise trials.

---

# 8. Canonical Files Going Forward

The following files are now the canonical Phase 1 outputs:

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

Older files generated by the earlier manual T5 mean-pooling implementation should not be used in future experiments.

In particular, files such as:

```text
scifact_query_normalized.npy
scifact_doc_normalized.npy
scifact_similarity_matrix.npy
scifact_rankings.npy
```

belong to the earlier audit implementation and are no longer canonical.

---

# 9. Environment

The project currently uses a pinned Python environment to avoid compatibility problems between PyTorch, NumPy, Transformers, and Hugging Face packages.

The environment should be recorded in:

```text
requirements-lock.txt
```

A teammate should reproduce the environment using the pinned versions rather than installing the newest versions of individual packages independently.

---

# 10. Git / Collaboration Notes

The following should be committed to GitHub:

```text
src/
results/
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

The embedding cache can be shared separately with collaborators so that they do not need to spend time recomputing all document embeddings.

---

# 11. Current Status Summary

```text
Phase 1A — Dataset + GTR Embeddings        ✅ Complete
Phase 1B — Clean Retrieval + Metrics       ✅ Complete
Phase 1 Audit / Sanity Check               ✅ Complete

Phase 2 — Query Geometry + Theory           ✅ Complete (σ grid is a placeholder)
Phase 3 — Gaussian Retrieval Experiments   ⬅ Next
Phase 4 — DP + Vec2Text Privacy            ⬜
Phase 5 — Regression / Prediction          ⬜
Phase 6 — Practical Extension              ⬜
```

The Phase 1 baseline is now frozen and should not be modified unless a clear implementation issue is discovered.
