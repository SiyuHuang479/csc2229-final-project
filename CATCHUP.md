# Teammate Catch-up Guide

This guide is for a teammate who wants to quickly reproduce the current project state and continue with **Phase 2**.

The current project status is:

```text
Phase 1A — SciFact + GTR Embeddings        ✅ Complete
Phase 1B — Clean Retrieval + Metrics       ✅ Complete
Phase 2  — Query Geometry + Theory         ⬅ Next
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
uv venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
uv venv .venv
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

# 7. Start Phase 2

Create a new file:

```text
src/phase2_geometry.py
```

Phase 2 should use the existing clean retrieval outputs rather than calling GTR again.

Main inputs:

```text
cache/scifact_similarity_matrix_gtr_st.npy
cache/scifact_rankings_gtr_st.npy
cache/scifact_query_ids.npy
cache/scifact_doc_ids.npy

results/scifact_query_retrieval_gtr_st.csv

data/scifact/
```

---

## 8. Phase 2 Tasks

For each query:

### Step 1 — Best relevant score

Identify the best-scoring relevant document:

```text
s_r
```

---

### Step 2 — Sort irrelevant competitors

Collect all irrelevant document scores and sort them:

```text
c_1 >= c_2 >= c_3 >= ...
```

---

### Step 3 — Compute signed Top-k margins

```text
M_1  = s_r - c_1
M_5  = s_r - c_5
M_10 = s_r - c_10
```

Keep the sign.

Do not use:

```text
abs(M_k)
```

Interpretation:

```text
M_k > 0
```

means the best relevant document is above the Top-k irrelevant boundary.

```text
M_k < 0
```

means it is already below that boundary.

---

### Step 4 — Save clean success indicators

For each query:

```text
clean_success_at_1
clean_success_at_5
clean_success_at_10
```

For the main Top-10 robustness analysis, use queries with:

```text
clean_success_at_10 == 1
```

These are queries that were successful before noise was added.

---

### Step 5 — Normalized margin

For each planned Gaussian noise level `sigma`, compute:

```text
M_k / sigma
```

for:

```text
k = 1, 5, 10
```

---

### Step 6 — Noise-aware competitive density

For each query and noise level:

```text
D_sigma = #{j : s_r - s_j < c * sigma}
```

where `j` ranges over irrelevant competitors.

Start with:

```text
c = 2
```

Then later test:

```text
c = 1
c = 2
c = 3
```

for sensitivity analysis.

---

### Step 7 — Pairwise theoretical probability

For each irrelevant competitor `j`:

```text
m_j = s_r - s_j
```

Compute:

```text
P_j(overtake)
=
Phi(
    -m_j / (sqrt(2) * sigma)
)
```

For a simple Top-k boundary approximation:

```text
P_boundary,k
=
Phi(
    -M_k / (sqrt(2) * sigma)
)
```

This is only an analytical approximation.

The empirical Top-k failure probability will be measured later using repeated Gaussian-noise trials.

---

## 9. Recommended Phase 2 Output

Save one row per:

```text
query × sigma
```

Recommended file:

```text
results/scifact_query_geometry.csv
```

Suggested columns:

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
```

For queries with multiple relevant documents, use the **best-scoring relevant document** for the analytical approximation.

Later empirical failure evaluation will use the stricter definition:

```text
failure@k = no relevant document remains in Top-k
```

---

# 10. What to Run vs. What Not to Run

## Recommended

```bash
uv pip install -r requirements-lock.txt
python src/phase1_retrieval.py
```

Then start:

```text
src/phase2_geometry.py
```

---

## Usually unnecessary

Do not rerun:

```bash
python src/phase1_baseline.py
```

unless you intentionally want to reproduce the embeddings from scratch.

That script runs GTR-base over all 5,183 SciFact documents and is the expensive part of Phase 1.

---

# 11. What to Commit

For Phase 2, commit:

```text
src/phase2_geometry.py
results/scifact_query_geometry.csv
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

Before starting Phase 2, confirm:

```text
[ ] Repo cloned
[ ] .venv created and activated
[ ] requirements-lock.txt installed
[ ] SciFact downloaded under data/scifact/
[ ] Shared cache files placed under cache/
[ ] phase1_retrieval.py reproduces canonical metrics
[ ] Ready to create src/phase2_geometry.py
```

Once all boxes are checked, the local environment is caught up and ready for Phase 2.
