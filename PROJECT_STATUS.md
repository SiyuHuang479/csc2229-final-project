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

- **Current stage:** Phases 1–5 complete; Phase 6 is next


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
│   ├── phase3_simple_plots.py
│   ├── phase4_vec2text_utils.py
│   ├── phase4_vec2text_smoke.py
│   ├── phase4_length_audit.py
│   ├── phase4_clean_length_sensitivity.py
│   ├── phase4_metrics.py
│   ├── phase4_vec2text_eval.py
│   ├── phase4_dp_accounting.py
│   └── phase4_tradeoff_analysis.py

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
│   └── phase4/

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


# 10. Phase 4 — Privacy Evaluation ✅ Complete


Phase 4 studies the privacy side of the Gaussian-noise trade-off.

It contains three completed parts.


## Phase 4A — Formal Gaussian Privacy Accounting ✅


Canonical GTR embeddings are unit-normalized, so under replacement adjacency:


```text
||z(x) - z(x')||₂ ≤ 2
```


Therefore the global L2 sensitivity is bounded by:


```text
Δ₂ ≤ 2
```


Using:


```text
δ = 1e-5
```


and the analytic Gaussian mechanism, the resulting formal guarantees are:


| σ | ε |
|---:|---:|
| 0.0025 | 323410.915 |
| 0.0050 | 81704.962 |
| 0.0075 | 36691.868 |
| 0.0100 | 20851.989 |
| 0.0150 | 9456.557 |
| 0.0200 | 5425.510 |
| 0.0250 | 3540.217 |
| 0.0300 | 2505.579 |
| 0.0400 | 1462.285 |
| 0.0500 | 969.646 |


The formal guarantee improves as sigma increases, but epsilon remains very large for every tested noise level. Therefore the current utility-preserving noise regime provides weak worst-case DP under the global sensitivity bound.


---


## Phase 4B — Empirical Vec2Text Inversion Privacy ✅


Vec2Text was successfully applied directly to the canonical cached GTR document embeddings using:


```text
ielabgroup/vec2text_gtr-base-st_inversion
ielabgroup/vec2text_gtr-base-st_corrector
```


The clean smoke test recovered meaningful source concepts, confirming that the stored clean embeddings leak non-trivial semantic information.


Because SciFact documents are long, a length audit was performed first:


```text
<= 32 tokens:    0 / 5183
<= 64 tokens:    0 / 5183
<=128 tokens:   80 / 5183
<=256 tokens: 1069 / 5183

median: 350 tokens
mean:   370.5 tokens
max:   2218 tokens
```


A clean length-sensitivity audit showed that Vec2Text Token F1 decreases strongly with document length:


| Length bin | Mean Token F1 |
|---|---:|
| <=128 | 0.2988 |
| 129–256 | 0.1365 |
| 257–512 | 0.1020 |
| >512 | 0.0647 |


The final empirical privacy experiment therefore uses a fixed stratified cohort of 40 documents:


```text
10 × <=128
10 × 129–256
10 × 257–512
10 × >512
```


All sigma values use the same documents.

Final overall Vec2Text results:


| σ | Token Precision | Token Recall | Token F1 | BLEU | Mean F1 Retention |
|---:|---:|---:|---:|---:|---:|
| 0.0000 | 0.6224 | 0.0901 | 0.1505 | 0.0036 | 1.0000 |
| 0.0025 | 0.5810 | 0.0837 | 0.1403 | 0.0023 | 0.9663 |
| 0.0050 | 0.5089 | 0.0723 | 0.1203 | 0.0021 | 0.8187 |
| 0.0075 | 0.5083 | 0.0690 | 0.1167 | 0.0012 | 0.8629 |
| 0.0100 | 0.4664 | 0.0644 | 0.1086 | 0.0009 | 0.8252 |
| 0.0150 | 0.4023 | 0.0503 | 0.0850 | 0.0011 | 0.6591 |
| 0.0200 | 0.3407 | 0.0459 | 0.0777 | 0.0007 | 0.6505 |
| 0.0250 | 0.3410 | 0.0412 | 0.0710 | 0.0007 | 0.5995 |
| 0.0300 | 0.2649 | 0.0326 | 0.0561 | 0.0004 | 0.4459 |
| 0.0400 | 0.3006 | 0.0356 | 0.0620 | 0.0005 | 0.5704 |
| 0.0500 | 0.2827 | 0.0333 | 0.0573 | 0.0005 | 0.5209 |


Main empirical finding:


> Vec2Text reconstruction quality decreases substantially overall as Gaussian noise increases.


BLEU is kept as a supplementary metric because the long SciFact references and short reconstructions create a strong floor effect.


---


## Phase 4C — Privacy–Utility Synthesis ✅


Phase 3 retrieval utility, Phase 4B empirical privacy, and Phase 4A formal privacy were merged using the shared sigma grid.


Clean baselines:


```text
Hit@10:             0.7400
NDCG@10:            0.5974
Vec2Text Token F1:  0.1505
Vec2Text Precision: 0.6224
```


A useful empirical trade-off appears around:


```text
σ ≈ 0.015–0.025
```


For example, at `σ = 0.015`:


```text
Hit@10:
0.7400 -> 0.7034
≈ 5% loss

Vec2Text Token F1:
0.1505 -> 0.0850
≈ 43.5% aggregate reduction
```


At larger sigma values, retrieval utility continues to decrease substantially while empirical inversion quality shows limited additional improvement.


The main Phase 4 conclusion is:


> Empirical attack resistance improves much earlier than strong worst-case differential privacy is achieved.


Phase 4 is now frozen unless a clear implementation issue is found.


---


# 11. Phase 5 — Query-Level Robustness Prediction ✅ Complete


Phase 5 tests whether clean query geometry predicts empirical Top-10 failure under Gaussian noise, and whether competitive density adds information beyond the normalized boundary margin.

It is purely tabular modeling on the Phase 2/3 outputs; no embeddings or noise trials are recomputed.


Script:


```text
src/phase5_robustness_prediction.py
```


Run:


```bash
python src/phase5_robustness_prediction.py
```


Runtime is about 20 seconds.


---


## Setup


Input:


```text
results/phase3_simple/merged_phase3_for_plotting.csv
```


Cohort:

- queries with clean Top-10 success (failure is only defined for them)
- **main analysis:** single-relevant clean queries — 204 queries × 10 σ = 2040 rows
- **sensitivity:** all clean queries (222, including 18 multi-relevant), and density windows c = 1, 3


Target:

- binomial: `n_fail = round(p_fail_at_10 × 500)` failures out of 500 trials
- fit as logistic regression on trial counts (sample weights), i.e. the maximum-likelihood binomial GLM


Models (pooled over σ):


| Model | Features |
|---|---|
| theory | `p_boundary_10` used directly, no fitting |
| margin | `normalized_margin_10` |
| density | `log1p(density_c2)` |
| margin_density | `normalized_margin_10` + `log1p(density_c2)` |
| margin_sigma | `normalized_margin_10` + `log σ` |
| margin_density_sigma | `normalized_margin_10` + `log1p(density_c2)` + `log σ` |


The first four models are the planned comparison. The two `*_sigma` models are an added control: the density window is proportional to σ, so in a pooled fit density can partly act as a σ proxy. The σ-controlled pair is therefore the main test of whether density adds information beyond margin. Note that margin + log σ can effectively recover the raw margin, so it is best read as "margin, recalibrated by noise level".


Validation:

- 5-fold `GroupKFold` by `query_id` — all σ rows of a query are held out together
- all reported metrics are out-of-fold (OOF)
- density gain: query-level cluster bootstrap (2000 resamples) of the OOF log-loss difference
- per-σ refits (σ fixed) as an independent check
- the in-sample likelihood-ratio test is saved but not used for conclusions: it treats all rows and trials as independent, so its p-values are anti-conservative


---


## Model Comparison


Single-relevant cohort, c = 2, OOF:


| Model | Log-loss / trial | Brier vs P_fail | Trial AUC | Fragile AUC |
|---|---:|---:|---:|---:|
| theory (no fit) | 0.2465 | 0.0196 | 0.9383 | 0.9837 |
| margin | 0.2135 | 0.0056 | 0.9382 | 0.9836 |
| density | 0.2196 | 0.0039 | 0.9385 | 0.9949 |
| margin + density | 0.2052 | 0.0015 | 0.9439 | 0.9977 |
| margin + log σ | 0.2038 | 0.0019 | 0.9442 | 0.9945 |
| margin + density + log σ | 0.2031 | 0.0014 | 0.9448 | 0.9965 |


Observations:

- The pairwise theory already ranks queries well (AUC 0.938). Fitting does not improve ranking much; it fixes **calibration**. The theory systematically under-predicts failure, increasingly so at large σ.
- Margin-only logistic regression has the same ranking as the theory (both are monotone in the normalized margin) but is far better calibrated.


---


## Does Density Add Information Beyond Margin?


| Comparison | c | Relative OOF log-loss gain | 95% bootstrap CI (absolute gain) |
|---|---:|---:|---|
| margin → margin + density | 1 | 0.03% | [−0.0004, 0.0005] |
| margin → margin + density | 2 | 3.90% | [0.0061, 0.0108] |
| margin → margin + density | 3 | 5.80% | [0.0102, 0.0147] |
| margin + log σ → + density | 1 | 0.02% | [−0.0001, 0.0002] |
| margin + log σ → + density | 2 | **0.35%** | [0.0002, 0.0013] |
| margin + log σ → + density | 3 | 1.34% | [0.0018, 0.0038] |


Per-σ refits (σ fixed, no σ confound) give density gains between −0.6% and +1.1%, growing only at the largest σ.


Interpretation:

> Most of the apparent pooled density gain is σ-dependent recalibration. Once σ is controlled, density's added predictive value is statistically detectable but practically negligible.


The all-clean cohort (222 queries) shows the same pattern (4.7% unadjusted vs 1.1% σ-controlled at c = 2).


---


## Residual Analysis


```text
residual = P_fail,empirical − P_boundary,theory
```


Mean residual by competitive density (c = 2, single-relevant):


| Density bin | Rows | Median margin | Mean P_fail | Mean P_theory | Mean residual | Frac. |residual| > 0.1 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 820 | 10.08 | 0.0017 | 0.0012 | 0.0005 | 0.000 |
| 1–2 | 341 | 4.94 | 0.0097 | 0.0063 | 0.0034 | 0.009 |
| 3–10 | 317 | 2.48 | 0.0640 | 0.0472 | 0.0168 | 0.088 |
| 11–50 | 280 | 1.44 | 0.2953 | 0.1908 | 0.1045 | 0.518 |
| > 50 | 282 | 0.59 | 0.6752 | 0.3409 | 0.3343 | 0.993 |


- The theory error is almost entirely **under-prediction**, and it grows steadily with density.
- Partial Spearman correlation of residual vs density, controlling for margin: **0.36** (query-bootstrap 95% CI 0.32–0.40); positive at every σ (0.19 to 0.80).
- Predicting large residuals (|residual| > 0.1, OOF AUC): margin 0.965, density 0.983, margin + log σ 0.989, margin + density + log σ 0.990.


Interpretation:

> Competitive density explains *why* the pairwise boundary model is miscalibrated: it treats competitors independently and misses the compounding effect of many near-boundary competitors. However, once the margin is recalibrated by noise level, density adds little further predictive power.


---


## Robust / Fragile Labels


Labels are assigned per (query, σ) from the best model by OOF log-loss (`margin_density_sigma`).


Two-class labelling (original plan):

```text
fragile : P_fail > 0.50
robust  : otherwise
```


Three-class labelling (main):

```text
robust    : P_fail < 0.10
uncertain : 0.10 ≤ P_fail ≤ 0.50
fragile   : P_fail > 0.50
```


Results:

- Two-class accuracy: 0.93–0.995 per σ; fragile precision 0.80–1.00 and recall 0.88–1.00 for σ ≥ 0.015 (too few fragile queries below that for stable rates).
- Three-class agreement: 0.89–0.98 per σ.
- No query is ever predicted robust when it is empirically fragile, or vice versa.
- Main error mode: at σ = 0.04–0.05 some queries are predicted robust but are empirically uncertain (10 and 8 queries) — the model under-predicts at the top of the σ grid.
- Query level: 115 queries are predicted to stay non-fragile over the whole σ grid; 89 become fragile within it.


Threshold sensitivity (robust cut-off ∈ {0.05, 0.10, 0.20} × fragile cut-off ∈ {0.3, 0.5, 0.7}):

- Agreement stays 0.94–0.96 pooled over σ for every combination.
- Zero robust ↔ fragile swaps for every combination except the narrowest buffer (0.20 / 0.30), which has 9 swaps out of 2040 rows.
- The "no swap" result therefore depends partly on having a buffer band, but it is not sensitive to the exact thresholds.
- The uncertain band grows at high σ (e.g. 36% of queries at σ = 0.05 with the 0.10 / 0.50 thresholds), which reduces the number of firmly-labelled queries.


---


## Phase 5 Outputs


```text
results/phase5/
    analysis_table.csv              per (query, σ): features, outcomes, OOF predictions, labels
    model_comparison.csv            pooled OOF metrics for every cohort / density c / model
    model_comparison_by_sigma.csv   pooled-model OOF metrics within each σ
    per_sigma_refit.csv             models refit separately at each σ
    coefficients.csv                full-data coefficients (standardized and raw)
    density_added_value.csv         bootstrap CIs and LR tests for the density gain
    residual_by_density_bin.csv
    residual_partial_correlation.csv
    large_residual_prediction.csv
    label_confusion_by_sigma.csv    three-class labels
    label_binary_by_sigma.csv       two-class labels
    label_threshold_sensitivity.csv
    query_labels.csv                per-query predicted / empirical break σ

plots/phase5/
    calibration.png                 OOF calibration of theory and the planned models
    auc_logloss_vs_sigma.png        AUC and log-loss per σ
    residual_vs_density.png         theory residual vs density, by margin tercile
    density_gain_by_sigma.png       density's log-loss gain in per-σ refits
```


---


## Phase 5 Conclusion


> Normalized margin is the main predictor of query fragility. The pairwise theory ranks queries correctly but under-predicts failure; a logistic recalibration fixes this. Competitive density explains where and why the theory under-predicts, but adds little predictive power once margin is recalibrated by noise level.


Not yet done (candidate extensions, outside the Phase 5 plan):

- a margin × log σ interaction, which may remove the high-σ under-prediction
- bootstrap CIs for the per-σ partial correlations
- worked example queries for each label


Phase 6 notes:

- k = 20 is not in `TOP_K_VALUES`; Phases 2–3 must be rerun before the k = 5 / 10 / 20 comparison.
- Phase 5 hard-codes SciFact and k = 10; it needs `--dataset` / `--k` parameters for NFCorpus and FiQA.
- NFCorpus and FiQA have many multi-relevant queries, so the single-relevant cohort may be too small there; the all-clean cohort is the likely main cohort for the cross-dataset comparison.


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


Canonical Phase 4 files:


```text
results/phase4/
plots/phase4/

src/phase4_vec2text_utils.py
src/phase4_vec2text_smoke.py
src/phase4_length_audit.py
src/phase4_clean_length_sensitivity.py
src/phase4_metrics.py
src/phase4_vec2text_eval.py
src/phase4_dp_accounting.py
src/phase4_tradeoff_analysis.py
```


Canonical Phase 5 files:


```text
results/phase5/
plots/phase5/

src/phase5_robustness_prediction.py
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


Phase 4 Vec2Text experiments use a separate environment:


```bash
source .venv-phase4/bin/activate
```


with Phase 4-specific dependencies recorded in:


```text
requirements-phase4.txt
```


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

Phase 4A — Formal DP Accounting             ✅ Complete
Phase 4B — Vec2Text Empirical Privacy      ✅ Complete
Phase 4C — Privacy–Utility Synthesis       ✅ Complete
Phase 4 — Privacy Evaluation               ✅ Complete

Phase 5 — Regression / Prediction          ✅ Complete

Phase 6 — Final Synthesis / Report          ⬅ Next
```


The Phase 1 baseline, Phase 2 geometry setup, Phase 3 empirical retrieval experiment, Phase 4 privacy evaluation, and Phase 5 robustness prediction are now frozen unless a clear implementation issue is discovered.


The next milestone is Phase 6: top-k sensitivity for fragile queries, NFCorpus / FiQA replication, final plots, and the report.
