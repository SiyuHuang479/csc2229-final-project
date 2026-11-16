# Teammate Catch-up Guide

This guide is for a teammate who wants to quickly reproduce the current project state and continue with **Phase 3**.

The current project status is:

```text
Phase 1A — SciFact + GTR Embeddings        ✅ Complete
Phase 1B — Clean Retrieval + Metrics       ✅ Complete
Phase 2  — Query Geometry + Theory         ✅ Complete (σ grid is a placeholder)
Phase 3  — Gaussian Retrieval Experiments  ⬅ Next
```

The recommended workflow is to **reuse the shared Phase 1 cache** instead of recomputing all GTR document embeddings.

---

## 1. Clone the repository

```bash
git clone <REPOSITORY_URL>
cd csc2229-project
```

---

## 2. Create the Python environment

Using `uv`:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
```

Use Python 3.11 or 3.12. The pinned `torch==2.2.2` and `numpy==1.26.4` have no builds for newer Python versions, and `scipy==1.17.1` needs at least 3.11. `uv` downloads the requested version automatically.

On Windows PowerShell:

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
```

---

## 3. Install the pinned dependencies

Use the committed environment file:

```bash
uv pip install -r requirements-lock.txt
```

Do not independently upgrade core packages such as:

```text
torch
numpy
transformers
sentence-transformers
datasets
huggingface-hub
pyarrow
```

The project uses pinned versions because newer combinations previously caused dependency conflicts.

---

## 4. Get the Phase 1 cache

The following files are not stored on GitHub and should be shared separately:

```text
cache/scifact_query_gtr_st.npy
cache/scifact_doc_gtr_st.npy
cache/scifact_query_ids.npy
cache/scifact_doc_ids.npy
cache/scifact_similarity_matrix_gtr_st.npy
cache/scifact_rankings_gtr_st.npy
```

Place them under:

```text
csc2229-project/cache/
```

Expected structure:

```text
csc2229-project/
├── cache/
│   ├── scifact_query_gtr_st.npy
│   ├── scifact_doc_gtr_st.npy
│   ├── scifact_query_ids.npy
│   ├── scifact_doc_ids.npy
│   ├── scifact_similarity_matrix_gtr_st.npy
│   └── scifact_rankings_gtr_st.npy
├── src/
├── results/
└── ...
```

With these files, there is **no need to rerun the expensive GTR document encoding**.

### Alternative: regenerate the cache

If the shared files are not available, regenerate them:

```bash
python src/phase1_baseline.py
python src/phase1_retrieval.py
```

The first script also downloads SciFact into `data/`, so step 5 can be skipped. Encoding took roughly 10 minutes on an Apple Silicon GPU.

Embeddings regenerated on a different machine differ from the shared ones by floating-point noise (about `1e-6` in the scores). All metrics and ranks of the best relevant documents are unchanged, but the result files are not byte-identical. `phase1_retrieval.py` rewrites the committed Phase 1 files in `results/`; restore them afterwards so the canonical versions stay in place:

```bash
git checkout -- results/scifact_clean_metrics_gtr_st.json results/scifact_query_retrieval_gtr_st.csv
```

---

## 5. Download SciFact locally

If `data/scifact/` is not already available, download it directly without recomputing embeddings:

```bash
python -c "from beir import util; util.download_and_unzip('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip', 'data')"
```

After this, the project should contain:

```text
data/scifact/
```

---

## 6. Verify the clean baseline

Run:

```bash
python src/phase1_retrieval.py
```

The expected results are approximately:

```text
Recall@1:  0.4565
Recall@5:  0.6468
Recall@10: 0.7243

Hit@1:     0.4833
Hit@5:     0.6667
Hit@10:    0.7400

MRR:       0.5726
MRR@10:    0.5664
NDCG@10:   0.5974
```

If these numbers match, the local setup is consistent with the canonical Phase 1 baseline.

At that point, **Phase 1 should not be modified** unless a real implementation bug is discovered.

---

# 7. Verify Phase 2

Run:

```bash
python src/phase2_geometry.py
```

It uses only the cached similarity matrix and the qrels, and finishes in seconds. It rewrites:

```text
results/scifact_query_geometry.csv
```

Expected summary:

```text
Queries: 300   Sigmas: [0.005, 0.01, 0.02, 0.05, 0.1]   Rows: 1500

clean_success@1:  145 / 300
clean_success@5:  200 / 300
clean_success@10: 222 / 300
```

The cohort sizes equal the Phase 1 `hit_at_k` counts.

---

## 8. What Phase 2 Produced

One row per:

```text
query × sigma
```

Columns:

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

Definitions, with `s_r` the best relevant score and `c_k` the k-th strongest irrelevant score:

```text
margin_k            = s_r - c_k                         (signed)
normalized_margin_k = margin_k / sigma
density_c           = #{j : s_r - s_j < c * sigma}      (j irrelevant)
p_boundary_k        = Phi(-margin_k / (sqrt(2) * sigma))
expected_overtakes  = sum_j Phi(-(s_r - s_j) / (sqrt(2) * sigma))
```

For queries with multiple relevant documents, the best-scoring relevant document is used.

See `PROJECT_STATUS.md` section 7 for the results table and observations.

---

## 9. Open Items Before Phase 3

### The σ grid is a placeholder

`src/phase2_geometry.py` currently uses:

```text
SIGMAS = [0.005, 0.01, 0.02, 0.05, 0.1]
```

Phase 3 must use the same grid. To change it, edit `SIGMAS` at the top of the script, rerun, and commit the regenerated CSV.

The transition from mostly robust to mostly broken appears to lie roughly between `0.005` and `0.03`, so a denser grid in that range may be more informative.

### Noise model assumption

The Phase 2 formulas assume:

```text
- independent N(0, sigma^2 I) noise on each stored document embedding
- the query embedding is clean and unit-norm
- noisy document embeddings are not re-normalized
```

Each score then receives independent `N(0, sigma^2)` noise. If Phase 3 perturbs embeddings differently, the formulas need adjusting.

### Phase 1 script is behind its committed results

The committed `results/scifact_clean_metrics_gtr_st.json` has an `embedding_model` field and the committed `results/scifact_query_retrieval_gtr_st.csv` has `top10_doc_ids` and `top10_scores` columns that the committed `src/phase1_retrieval.py` does not write. The newer version of that script should be pushed.

---

## 10. Start Phase 3

Phase 3 measures the empirical Top-k failure probability with repeated Gaussian-noise trials and compares it against the Phase 2 predictions.

Main inputs:

```text
cache/scifact_query_gtr_st.npy
cache/scifact_doc_gtr_st.npy
cache/scifact_query_ids.npy
cache/scifact_doc_ids.npy

results/scifact_query_geometry.csv

data/scifact/
```

Empirical failure uses the stricter definition:

```text
failure@k = no relevant document remains in Top-k
```

For noise-induced failure at Top-k, evaluate only queries with:

```text
clean_success_at_k == 1
```

Other queries are kept for overall retrieval statistics but are not counted as failures caused by noise.

---

# 11. What to Commit

Commit:

```text
src/
results/
PROJECT_STATUS.md
CATCHUP.md
```

and any small plots/config files created later.

Do not commit:

```text
data/
cache/
.venv/
```

---

# Quick Catch-up Checklist

Before starting Phase 3, confirm:

```text
[ ] Repo cloned
[ ] .venv created with Python 3.12 and activated
[ ] requirements-lock.txt installed
[ ] SciFact downloaded under data/scifact/
[ ] Cache files placed under cache/ (shared or regenerated)
[ ] phase1_retrieval.py reproduces canonical metrics
[ ] phase2_geometry.py reproduces the cohort sizes
[ ] σ grid and noise model agreed for Phase 3
```

Once all boxes are checked, the local environment is caught up and ready for Phase 3.
