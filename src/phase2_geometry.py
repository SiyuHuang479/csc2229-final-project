"""
Phase 2: Query geometry and analytical Gaussian failure model for a BEIR dataset.

Uses the cached clean similarity matrix from Phase 1 (no model calls).

Run examples:
    python src/phase2_geometry.py --dataset scifact
    python src/phase2_geometry.py --dataset nfcorpus

For each query:
    s_r   = score of the best-scoring relevant document
    c_k   = score of the k-th strongest irrelevant document
    M_k   = s_r - c_k                      (signed Top-k boundary margin)

For each query x sigma:
    M_k / sigma                            (normalized margin)
    D_sigma(c) = #{j : s_r - s_j < c * sigma}     over irrelevant j
    P_boundary,k = Phi(-M_k / (sqrt(2) * sigma))
    expected_overtakes = sum_j Phi(-m_j / (sqrt(2) * sigma)),  m_j = s_r - s_j

Noise model behind the formulas: independent N(0, sigma^2 I) noise is added
to each stored document embedding, the query is clean and unit-norm, and
noisy documents are not re-normalized. Each score then receives independent
N(0, sigma^2) noise, so a score difference has standard deviation
sqrt(2) * sigma.

Inputs:
    cache/{dataset}_similarity_matrix_gtr_st.npy
    cache/{dataset}_query_ids.npy
    cache/{dataset}_doc_ids.npy
    data/{dataset}/qrels/test.tsv

Output:
    results/{dataset}_query_geometry.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

from experiment_config import (
    CACHE_DIR,
    DATASET_NAME as DEFAULT_DATASET_NAME,
    DATA_DIR,
    DENSITY_C_VALUES,
    RESULTS_DIR,
    SIGMAS,
    TOP_K_VALUES,
)


# ============================================================
# Configuration
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute query geometry for a BEIR dataset."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help=f"BEIR dataset name (default: {DEFAULT_DATASET_NAME}).",
    )
    return parser.parse_args()


args = parse_args()
DATASET_NAME = args.dataset


# ============================================================
# Load Phase 1 outputs and qrels
# ============================================================

similarity_matrix = np.load(
    CACHE_DIR / f"{DATASET_NAME}_similarity_matrix_gtr_st.npy"
).astype(np.float64)

query_ids = np.load(CACHE_DIR / f"{DATASET_NAME}_query_ids.npy").astype(str)
doc_ids = np.load(CACHE_DIR / f"{DATASET_NAME}_doc_ids.npy").astype(str)

assert similarity_matrix.shape == (len(query_ids), len(doc_ids))

doc_id_to_index = {doc_id: index for index, doc_id in enumerate(doc_ids)}

qrels_table = pd.read_csv(
    DATA_DIR / DATASET_NAME / "qrels" / "test.tsv",
    sep="\t",
    dtype={"query-id": str, "corpus-id": str},
)
qrels_table = qrels_table[qrels_table["score"] > 0]

relevant_indices_by_query = {
    query_id: [doc_id_to_index[doc_id] for doc_id in group["corpus-id"]]
    for query_id, group in qrels_table.groupby("query-id")
}


# ============================================================
# Query geometry
# ============================================================

max_k = max(TOP_K_VALUES)
rows = []

for query_index, query_id in enumerate(query_ids):

    relevant_indices = relevant_indices_by_query.get(query_id)

    if not relevant_indices:
        continue

    scores = similarity_matrix[query_index]

    relevant_mask = np.zeros(len(doc_ids), dtype=bool)
    relevant_mask[relevant_indices] = True

    # s_r: best-scoring relevant document.
    best_relevant_score = scores[relevant_mask].max()

    # c_1 >= c_2 >= ...: irrelevant competitors, strongest first.
    irrelevant_scores = np.sort(scores[~relevant_mask])[::-1]

    # m_j = s_r - s_j for every irrelevant competitor (signed).
    pairwise_margins = best_relevant_score - irrelevant_scores

    # The best relevant document sits at rank 1 + (number of irrelevant
    # documents scoring above it), so success@k is equivalent to M_k > 0.
    best_relevant_rank = 1 + int((pairwise_margins < 0).sum())

    query_row = {
        "query_id": query_id,
        "num_relevant_docs": len(relevant_indices),
        "best_relevant_rank": best_relevant_rank,
        "best_relevant_score": best_relevant_score,
    }

    for k in TOP_K_VALUES:
        query_row[f"clean_success_at_{k}"] = int(best_relevant_rank <= k)

    for k in TOP_K_VALUES:
        query_row[f"margin_{k}"] = pairwise_margins[k - 1]

    for sigma in SIGMAS:

        row = dict(query_row)
        row["sigma"] = sigma

        for k in TOP_K_VALUES:
            row[f"normalized_margin_{k}"] = query_row[f"margin_{k}"] / sigma

        for c in DENSITY_C_VALUES:
            row[f"density_c{c}"] = int((pairwise_margins < c * sigma).sum())

        # P_j(overtake) = Phi(-m_j / (sqrt(2) * sigma)) per competitor.
        pairwise_overtake = norm.cdf(-pairwise_margins / (np.sqrt(2) * sigma))

        for k in TOP_K_VALUES:
            row[f"p_boundary_{k}"] = pairwise_overtake[k - 1]

        # Sum of pairwise probabilities = expected number of irrelevant
        # documents ranked above the best relevant document under noise.
        row["expected_overtakes"] = pairwise_overtake.sum()

        rows.append(row)


# ============================================================
# Save
# ============================================================

column_order = (
    ["query_id", "sigma", "num_relevant_docs",
     "best_relevant_rank", "best_relevant_score"]
    + [f"clean_success_at_{k}" for k in TOP_K_VALUES]
    + [f"margin_{k}" for k in TOP_K_VALUES]
    + [f"normalized_margin_{k}" for k in TOP_K_VALUES]
    + [f"density_c{c}" for c in DENSITY_C_VALUES]
    + [f"p_boundary_{k}" for k in TOP_K_VALUES]
    + ["expected_overtakes"]
)

geometry = pd.DataFrame(rows)[column_order]

RESULTS_DIR.mkdir(exist_ok=True)
output_path = RESULTS_DIR / f"{DATASET_NAME}_query_geometry.csv"
geometry.to_csv(output_path, index=False)


# ============================================================
# Summary
# ============================================================

per_query = geometry.drop_duplicates("query_id")

print(f"Queries: {len(per_query)}   Sigmas: {SIGMAS}   Rows: {len(geometry)}")

print("\nClean success cohorts")
for k in TOP_K_VALUES:
    count = int(per_query[f"clean_success_at_{k}"].sum())
    print(f"  clean_success@{k}: {count} / {len(per_query)}")

print("\nSigned margin quantiles (all queries)")
print(
    per_query[[f"margin_{k}" for k in TOP_K_VALUES]]
    .quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    .round(4)
    .to_string()
)

cohort = geometry[geometry[f"clean_success_at_{max_k}"] == 1]

print(f"\nclean_success@{max_k} cohort, mean per sigma")
print(
    cohort.groupby("sigma")[
        [f"p_boundary_{max_k}", "density_c2", "expected_overtakes"]
    ]
    .mean()
    .round(4)
    .to_string()
)

print(f"\nSaved:\n{output_path}")
