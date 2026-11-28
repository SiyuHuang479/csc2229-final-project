"""
Phase 1B: Clean retrieval baseline for a BEIR dataset.

Uses cached normalized GTR-base embeddings to perform
exact cosine-similarity retrieval.

Run examples:
    python src/phase1_retrieval.py --dataset scifact
    python src/phase1_retrieval.py --dataset nfcorpus

Outputs:

cache/
    {dataset}_similarity_matrix_gtr_st.npy
    {dataset}_rankings_gtr_st.npy

results/
    {dataset}_clean_metrics_gtr_st.json
    {dataset}_query_retrieval_gtr_st.csv

Metrics:
    Recall@1/5/10
    Hit@1/5/10
    MRR
    MRR@10
    NDCG@10
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from beir.datasets.data_loader import GenericDataLoader


# ============================================================
# Configuration
# ============================================================

DEFAULT_DATASET_NAME = "scifact"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run clean GTR retrieval for a BEIR dataset."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help=f"BEIR dataset name (default: {DEFAULT_DATASET_NAME}).",
    )
    return parser.parse_args()


args = parse_args()
DATASET_NAME = args.dataset

DATA_DIR = Path("data")
CACHE_DIR = Path("cache")
RESULTS_DIR = Path("results")

TOP_K_VALUES = [1, 5, 10]


# ============================================================
# Load embeddings
# ============================================================

print("Loading cached GTR embeddings...")

query_embeddings = np.load(
    CACHE_DIR
    / f"{DATASET_NAME}_query_gtr_st.npy"
)

doc_embeddings = np.load(
    CACHE_DIR
    / f"{DATASET_NAME}_doc_gtr_st.npy"
)

query_ids = np.load(
    CACHE_DIR
    / f"{DATASET_NAME}_query_ids.npy"
).astype(str)

doc_ids = np.load(
    CACHE_DIR
    / f"{DATASET_NAME}_doc_ids.npy"
).astype(str)


assert query_embeddings.shape[0] == len(query_ids)
assert doc_embeddings.shape[0] == len(doc_ids)

print(
    f"Query embeddings: {query_embeddings.shape}"
)

print(
    f"Document embeddings: {doc_embeddings.shape}"
)


# ============================================================
# Load dataset labels
# ============================================================

dataset_folder = (
    DATA_DIR
    / DATASET_NAME
)

corpus, queries, qrels = GenericDataLoader(
    data_folder=str(dataset_folder)
).load(split="test")


# Normalize qrel keys to strings.
qrels = {
    str(query_id): {
        str(doc_id): relevance
        for doc_id, relevance
        in doc_map.items()
    }
    for query_id, doc_map
    in qrels.items()
}


# ============================================================
# Exact cosine retrieval
# ============================================================

print("\nComputing exact cosine similarity...")

# Embeddings are already unit-normalized, therefore:
#
# cosine(q, d) = q^T d

similarity_matrix = (
    query_embeddings
    @ doc_embeddings.T
)

rankings = np.argsort(
    -similarity_matrix,
    axis=1,
).astype(np.int32)


CACHE_DIR.mkdir(exist_ok=True)

np.save(
    CACHE_DIR
    / f"{DATASET_NAME}_similarity_matrix_gtr_st.npy",
    similarity_matrix.astype(np.float32),
)

np.save(
    CACHE_DIR
    / f"{DATASET_NAME}_rankings_gtr_st.npy",
    rankings,
)


# ============================================================
# Lookup maps
# ============================================================

doc_id_to_index = {
    doc_id: index
    for index, doc_id
    in enumerate(doc_ids)
}


# ============================================================
# Metrics
# ============================================================

def recall_at_k(
    ranked_doc_ids,
    relevant_docs,
    k,
):
    """
    Fraction of all relevant documents retrieved
    within the Top-k.
    """

    retrieved = set(
        ranked_doc_ids[:k]
    )

    return (
        len(
            retrieved.intersection(
                relevant_docs
            )
        )
        / len(relevant_docs)
    )


def hit_at_k(
    ranked_doc_ids,
    relevant_docs,
    k,
):
    """
    Returns 1 if at least one relevant document
    appears in the Top-k.
    """

    retrieved = set(
        ranked_doc_ids[:k]
    )

    return float(
        bool(
            retrieved.intersection(
                relevant_docs
            )
        )
    )


def reciprocal_rank(
    ranked_doc_ids,
    relevant_docs,
    cutoff=None,
):
    """
    Reciprocal rank of the first relevant document.

    cutoff=None:
        Full-ranking RR

    cutoff=10:
        RR@10
    """

    docs = (
        ranked_doc_ids
        if cutoff is None
        else ranked_doc_ids[:cutoff]
    )

    for rank, doc_id in enumerate(
        docs,
        start=1,
    ):
        if doc_id in relevant_docs:
            return 1.0 / rank

    return 0.0


def dcg(relevance_scores):
    """
    Discounted cumulative gain.
    """

    score = 0.0

    for index, relevance in enumerate(
        relevance_scores
    ):

        rank = index + 1

        gain = (
            (2 ** relevance)
            - 1
        )

        discount = np.log2(
            rank + 1
        )

        score += (
            gain
            / discount
        )

    return score


def ndcg_at_k(
    ranked_doc_ids,
    qrel_map,
    k,
):
    """
    Normalized discounted cumulative gain.
    """

    retrieved_relevance = [
        qrel_map.get(
            doc_id,
            0,
        )
        for doc_id
        in ranked_doc_ids[:k]
    ]

    actual_dcg = dcg(
        retrieved_relevance
    )

    ideal_relevance = sorted(
        qrel_map.values(),
        reverse=True,
    )[:k]

    ideal_dcg = dcg(
        ideal_relevance
    )

    if ideal_dcg == 0:
        return 0.0

    return (
        actual_dcg
        / ideal_dcg
    )


# ============================================================
# Evaluate each query
# ============================================================

print("Evaluating retrieval...")

query_results = []

recall_scores = {
    k: []
    for k in TOP_K_VALUES
}

hit_scores = {
    k: []
    for k in TOP_K_VALUES
}

rr_scores = []
rr10_scores = []
ndcg10_scores = []


for query_index, query_id in enumerate(
    query_ids
):

    ranked_indices = rankings[
        query_index
    ]

    ranked_doc_ids = [
        doc_ids[index]
        for index
        in ranked_indices
    ]

    ranked_scores = similarity_matrix[
        query_index,
        ranked_indices,
    ]

    qrel_map = qrels.get(
        query_id,
        {},
    )

    relevant_docs = {
        doc_id
        for doc_id, relevance
        in qrel_map.items()
        if relevance > 0
    }

    if not relevant_docs:
        continue


    # --------------------------------------------------------
    # Query-level metrics
    # --------------------------------------------------------

    query_recalls = {}
    query_hits = {}

    for k in TOP_K_VALUES:

        recall_value = recall_at_k(
            ranked_doc_ids,
            relevant_docs,
            k,
        )

        hit_value = hit_at_k(
            ranked_doc_ids,
            relevant_docs,
            k,
        )

        query_recalls[k] = (
            recall_value
        )

        query_hits[k] = (
            hit_value
        )

        recall_scores[k].append(
            recall_value
        )

        hit_scores[k].append(
            hit_value
        )


    rr = reciprocal_rank(
        ranked_doc_ids,
        relevant_docs,
    )

    rr10 = reciprocal_rank(
        ranked_doc_ids,
        relevant_docs,
        cutoff=10,
    )

    ndcg10 = ndcg_at_k(
        ranked_doc_ids,
        qrel_map,
        10,
    )

    rr_scores.append(rr)
    rr10_scores.append(rr10)
    ndcg10_scores.append(ndcg10)


    # --------------------------------------------------------
    # Find rank and score of every relevant document
    # --------------------------------------------------------

    inverse_ranking = np.empty(
        len(doc_ids),
        dtype=np.int32,
    )

    inverse_ranking[
        ranked_indices
    ] = np.arange(
        len(doc_ids)
    )


    relevant_info = []

    for relevant_doc_id in relevant_docs:

        doc_index = doc_id_to_index[
            relevant_doc_id
        ]

        relevant_info.append(
            {
                "doc_id":
                    relevant_doc_id,

                "rank":
                    int(
                        inverse_ranking[
                            doc_index
                        ]
                    )
                    + 1,

                "score":
                    float(
                        similarity_matrix[
                            query_index,
                            doc_index,
                        ]
                    ),
            }
        )


    relevant_info.sort(
        key=lambda item:
            item["rank"]
    )

    best_relevant = (
        relevant_info[0]
    )


    # --------------------------------------------------------
    # Strongest irrelevant competitor
    # --------------------------------------------------------

    strongest_irrelevant_doc_id = None
    strongest_irrelevant_score = None
    strongest_irrelevant_rank = None

    for rank_position, (
        doc_id,
        score,
    ) in enumerate(
        zip(
            ranked_doc_ids,
            ranked_scores,
        ),
        start=1,
    ):

        if doc_id not in relevant_docs:

            strongest_irrelevant_doc_id = (
                doc_id
            )

            strongest_irrelevant_score = float(
                score
            )

            strongest_irrelevant_rank = (
                rank_position
            )

            break


    clean_top1_margin = (
        best_relevant["score"]
        -
        strongest_irrelevant_score
    )


    # --------------------------------------------------------
    # Save query result
    # --------------------------------------------------------

    query_results.append(
        {
            "query_id":
                query_id,

            "query_text":
                queries[query_id],

            "num_relevant_docs":
                len(relevant_docs),

            "best_relevant_doc_id":
                best_relevant["doc_id"],

            "best_relevant_rank":
                best_relevant["rank"],

            "best_relevant_score":
                best_relevant["score"],

            "strongest_irrelevant_doc_id":
                strongest_irrelevant_doc_id,

            "strongest_irrelevant_rank":
                strongest_irrelevant_rank,

            "strongest_irrelevant_score":
                strongest_irrelevant_score,

            "clean_top1_margin":
                clean_top1_margin,

            "recall_at_1":
                query_recalls[1],

            "recall_at_5":
                query_recalls[5],

            "recall_at_10":
                query_recalls[10],

            "hit_at_1":
                query_hits[1],

            "hit_at_5":
                query_hits[5],

            "hit_at_10":
                query_hits[10],

            "reciprocal_rank":
                rr,

            "reciprocal_rank_at_10":
                rr10,

            "ndcg_at_10":
                ndcg10,

            "relevant_doc_ids":
                json.dumps(
                    [
                        item["doc_id"]
                        for item
                        in relevant_info
                    ]
                ),

            "relevant_doc_ranks":
                json.dumps(
                    [
                        item["rank"]
                        for item
                        in relevant_info
                    ]
                ),

            "relevant_doc_scores":
                json.dumps(
                    [
                        item["score"]
                        for item
                        in relevant_info
                    ]
                ),
        }
    )


# ============================================================
# Aggregate metrics
# ============================================================

overall_metrics = {
    "dataset":
        DATASET_NAME,

    "num_queries":
        len(query_results),

    "num_documents":
        len(doc_ids),

    "recall_at_1":
        float(
            np.mean(
                recall_scores[1]
            )
        ),

    "recall_at_5":
        float(
            np.mean(
                recall_scores[5]
            )
        ),

    "recall_at_10":
        float(
            np.mean(
                recall_scores[10]
            )
        ),

    "hit_at_1":
        float(
            np.mean(
                hit_scores[1]
            )
        ),

    "hit_at_5":
        float(
            np.mean(
                hit_scores[5]
            )
        ),

    "hit_at_10":
        float(
            np.mean(
                hit_scores[10]
            )
        ),

    "mrr":
        float(
            np.mean(
                rr_scores
            )
        ),

    "mrr_at_10":
        float(
            np.mean(
                rr10_scores
            )
        ),

    "ndcg_at_10":
        float(
            np.mean(
                ndcg10_scores
            )
        ),
}


# ============================================================
# Save results
# ============================================================

RESULTS_DIR.mkdir(
    exist_ok=True
)

metrics_path = (
    RESULTS_DIR
    / f"{DATASET_NAME}_clean_metrics_gtr_st.json"
)

query_results_path = (
    RESULTS_DIR
    / f"{DATASET_NAME}_query_retrieval_gtr_st.csv"
)


with open(
    metrics_path,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        overall_metrics,
        file,
        indent=2,
    )


pd.DataFrame(
    query_results
).to_csv(
    query_results_path,
    index=False,
)


# ============================================================
# Print summary
# ============================================================

print(f"\nClean {DATASET_NAME} retrieval results")
print("-" * 40)

print(
    f"Recall@1:  "
    f"{overall_metrics['recall_at_1']:.4f}"
)

print(
    f"Recall@5:  "
    f"{overall_metrics['recall_at_5']:.4f}"
)

print(
    f"Recall@10: "
    f"{overall_metrics['recall_at_10']:.4f}"
)

print(
    f"Hit@1:     "
    f"{overall_metrics['hit_at_1']:.4f}"
)

print(
    f"Hit@5:     "
    f"{overall_metrics['hit_at_5']:.4f}"
)

print(
    f"Hit@10:    "
    f"{overall_metrics['hit_at_10']:.4f}"
)

print(
    f"MRR:       "
    f"{overall_metrics['mrr']:.4f}"
)

print(
    f"MRR@10:    "
    f"{overall_metrics['mrr_at_10']:.4f}"
)

print(
    f"NDCG@10:   "
    f"{overall_metrics['ndcg_at_10']:.4f}"
)

print("\nSaved:")
print(metrics_path)
print(query_results_path)

print("\nPhase 1 complete.")