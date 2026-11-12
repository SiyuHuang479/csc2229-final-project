"""
Phase 1B: Audit the clean SciFact retrieval baseline.

Uses the OFFICIAL SentenceTransformer GTR-base embeddings.

This script computes:

System-level metrics:
    - Recall@1
    - Recall@5
    - Recall@10
    - Hit@1
    - Hit@5
    - Hit@10
    - Full MRR
    - MRR@10
    - NDCG@10

Query-level information:
    - relevant document ranks
    - relevant scores
    - strongest irrelevant competitor
    - clean Top-1 margin
    - Top-10 results

It also performs a small manual inspection of:
    - 3 successful Top-10 queries
    - 2 failed Top-10 queries
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from beir.datasets.data_loader import GenericDataLoader


# ============================================================
# Configuration
# ============================================================

DATASET_NAME = "scifact"
MODEL_NAME = "sentence-transformers/gtr-t5-base"

DATA_DIR = Path("data")
CACHE_DIR = Path("cache")
RESULTS_DIR = Path("results")

TOP_K_VALUES = [1, 5, 10]
NDCG_K = 10

NUM_SUCCESS_EXAMPLES = 3
NUM_FAILURE_EXAMPLES = 2


# ============================================================
# Step 1: Load OFFICIAL GTR embeddings
# ============================================================

print("=" * 70)
print("STEP 1: Loading official GTR embeddings")
print("=" * 70)

query_embedding_path = (
    CACHE_DIR / "scifact_query_gtr_st.npy"
)

doc_embedding_path = (
    CACHE_DIR / "scifact_doc_gtr_st.npy"
)

query_id_path = (
    CACHE_DIR / "scifact_query_ids.npy"
)

doc_id_path = (
    CACHE_DIR / "scifact_doc_ids.npy"
)


for path in [
    query_embedding_path,
    doc_embedding_path,
    query_id_path,
    doc_id_path,
]:
    if not path.exists():

        raise FileNotFoundError(
            f"Missing {path}.\n"
            "Run src/phase1_baseline.py first."
        )


query_embeddings = np.load(
    query_embedding_path
)

doc_embeddings = np.load(
    doc_embedding_path
)

query_ids = np.load(
    query_id_path
).astype(str)

doc_ids = np.load(
    doc_id_path
).astype(str)


print(
    "Query embeddings:",
    query_embeddings.shape,
)

print(
    "Document embeddings:",
    doc_embeddings.shape,
)


assert query_embeddings.shape == (
    len(query_ids),
    768,
)

assert doc_embeddings.shape == (
    len(doc_ids),
    768,
)


# ============================================================
# Step 2: Verify normalization
# ============================================================

print("\n" + "=" * 70)
print("STEP 2: Checking normalization")
print("=" * 70)

query_norms = np.linalg.norm(
    query_embeddings,
    axis=1,
)

doc_norms = np.linalg.norm(
    doc_embeddings,
    axis=1,
)

print(
    "Query norm range:",
    query_norms.min(),
    "to",
    query_norms.max(),
)

print(
    "Document norm range:",
    doc_norms.min(),
    "to",
    doc_norms.max(),
)


assert np.allclose(
    query_norms,
    1.0,
    atol=1e-5,
)

assert np.allclose(
    doc_norms,
    1.0,
    atol=1e-5,
)

print("Normalization check passed.")


# ============================================================
# Step 3: Load SciFact dataset / qrels
# ============================================================

print("\n" + "=" * 70)
print("STEP 3: Loading SciFact labels")
print("=" * 70)

dataset_folder = DATA_DIR / DATASET_NAME

corpus, queries, qrels = GenericDataLoader(
    data_folder=str(dataset_folder)
).load(split="test")

print("Corpus:", len(corpus))
print("Queries:", len(queries))
print("Qrels:", len(qrels))


# Convert keys to strings for safety.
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
# Step 4: Exact cosine retrieval
# ============================================================

print("\n" + "=" * 70)
print("STEP 4: Exact cosine retrieval")
print("=" * 70)

"""
Because all embeddings are unit-norm:

    cosine(q, d) = q dot d

No approximate index is used.
"""

similarity_matrix = (
    query_embeddings
    @ doc_embeddings.T
)


print(
    "Similarity matrix:",
    similarity_matrix.shape,
)


# Rank highest score first.
rankings = np.argsort(
    -similarity_matrix,
    axis=1,
).astype(np.int32)


CACHE_DIR.mkdir(exist_ok=True)

np.save(
    CACHE_DIR
    / "scifact_similarity_matrix_gtr_st.npy",
    similarity_matrix.astype(np.float32),
)

np.save(
    CACHE_DIR
    / "scifact_rankings_gtr_st.npy",
    rankings,
)


# ============================================================
# Step 5: Lookup maps
# ============================================================

doc_id_to_index = {
    doc_id: index
    for index, doc_id
    in enumerate(doc_ids)
}


# ============================================================
# Metric functions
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

    if not relevant_docs:
        return 0.0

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
    1 if Top-k contains at least one relevant doc,
    otherwise 0.
    """

    retrieved = set(
        ranked_doc_ids[:k]
    )

    return float(
        len(
            retrieved.intersection(
                relevant_docs
            )
        ) > 0
    )


def reciprocal_rank(
    ranked_doc_ids,
    relevant_docs,
    cutoff=None,
):
    """
    Reciprocal rank of the first relevant document.

    cutoff=None:
        full-ranking RR

    cutoff=10:
        RR@10
    """

    if cutoff is None:
        docs_to_check = ranked_doc_ids
    else:
        docs_to_check = (
            ranked_doc_ids[:cutoff]
        )

    for rank, doc_id in enumerate(
        docs_to_check,
        start=1,
    ):
        if doc_id in relevant_docs:
            return 1.0 / rank

    return 0.0


def dcg(relevance_scores):
    score = 0.0

    for index, relevance in enumerate(
        relevance_scores
    ):

        rank = index + 1

        gain = (
            (2 ** relevance) - 1
        )

        discount = np.log2(
            rank + 1
        )

        score += gain / discount

    return score


def ndcg_at_k(
    ranked_doc_ids,
    qrel_map,
    k,
):
    retrieved_relevance = [
        qrel_map.get(doc_id, 0)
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

    return actual_dcg / ideal_dcg


# ============================================================
# Step 6: Evaluate every query
# ============================================================

print("\n" + "=" * 70)
print("STEP 5: Computing retrieval metrics")
print("=" * 70)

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
ndcg_scores = []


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


    # --------------------------------------------------------
    # Relevant documents
    # --------------------------------------------------------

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
    # Recall + Hit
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


    # --------------------------------------------------------
    # MRR
    # --------------------------------------------------------

    rr = reciprocal_rank(
        ranked_doc_ids,
        relevant_docs,
        cutoff=None,
    )

    rr10 = reciprocal_rank(
        ranked_doc_ids,
        relevant_docs,
        cutoff=10,
    )

    rr_scores.append(rr)
    rr10_scores.append(rr10)


    # --------------------------------------------------------
    # NDCG@10
    # --------------------------------------------------------

    ndcg10 = ndcg_at_k(
        ranked_doc_ids,
        qrel_map,
        10,
    )

    ndcg_scores.append(
        ndcg10
    )


    # --------------------------------------------------------
    # Inverse ranking:
    # doc index -> rank position
    # --------------------------------------------------------

    inverse_ranking = np.empty(
        len(doc_ids),
        dtype=np.int32,
    )

    inverse_ranking[
        ranked_indices
    ] = np.arange(
        len(doc_ids),
        dtype=np.int32,
    )


    # --------------------------------------------------------
    # Relevant doc information
    # --------------------------------------------------------

    relevant_info = []

    for relevant_doc_id in relevant_docs:

        doc_index = doc_id_to_index[
            relevant_doc_id
        ]

        rank = (
            int(
                inverse_ranking[
                    doc_index
                ]
            )
            + 1
        )

        score = float(
            similarity_matrix[
                query_index,
                doc_index,
            ]
        )

        relevant_info.append(
            {
                "doc_id":
                    relevant_doc_id,

                "rank":
                    rank,

                "score":
                    score,
            }
        )


    relevant_info.sort(
        key=lambda item:
            item["rank"]
    )

    best_relevant = (
        relevant_info[0]
    )

    best_relevant_doc_id = (
        best_relevant["doc_id"]
    )

    best_relevant_rank = (
        best_relevant["rank"]
    )

    best_relevant_score = (
        best_relevant["score"]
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

            strongest_irrelevant_score = (
                float(score)
            )

            strongest_irrelevant_rank = (
                rank_position
            )

            break


    clean_top1_margin = (
        best_relevant_score
        -
        strongest_irrelevant_score
    )


    # --------------------------------------------------------
    # Save Top-10
    # --------------------------------------------------------

    top10_doc_ids = (
        ranked_doc_ids[:10]
    )

    top10_scores = [
        float(score)
        for score
        in ranked_scores[:10]
    ]


    query_results.append(
        {
            "query_id":
                query_id,

            "query_text":
                queries[query_id],

            "num_relevant_docs":
                len(relevant_docs),

            "best_relevant_doc_id":
                best_relevant_doc_id,

            "best_relevant_rank":
                best_relevant_rank,

            "best_relevant_score":
                best_relevant_score,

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

            "top10_doc_ids":
                json.dumps(
                    top10_doc_ids
                ),

            "top10_scores":
                json.dumps(
                    top10_scores
                ),
        }
    )


# ============================================================
# Step 7: Aggregate results
# ============================================================

overall_metrics = {
    "dataset":
        DATASET_NAME,

    "embedding_model":
        MODEL_NAME
        if "MODEL_NAME" in globals()
        else "sentence-transformers/gtr-t5-base",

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
                ndcg_scores
            )
        ),
}


# ============================================================
# Step 8: Print metrics
# ============================================================

print("\n" + "=" * 70)
print("OFFICIAL GTR CLEAN RETRIEVAL RESULTS")
print("=" * 70)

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

print()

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

print()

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


# ============================================================
# Step 9: Save official results
# ============================================================

RESULTS_DIR.mkdir(
    exist_ok=True
)

metrics_path = (
    RESULTS_DIR
    / "scifact_clean_metrics_gtr_st.json"
)

query_results_path = (
    RESULTS_DIR
    / "scifact_query_retrieval_gtr_st.csv"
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


query_results_df = pd.DataFrame(
    query_results
)

query_results_df.to_csv(
    query_results_path,
    index=False,
)

print("\nSaved:")
print(metrics_path)
print(query_results_path)


# ============================================================
# Step 10: Compare against OLD manual-pooling baseline
# ============================================================

old_metrics_path = (
    RESULTS_DIR
    / "scifact_clean_metrics.json"
)

if old_metrics_path.exists():

    print("\n" + "=" * 70)
    print("OLD vs OFFICIAL GTR COMPARISON")
    print("=" * 70)

    with open(
        old_metrics_path,
        "r",
        encoding="utf-8",
    ) as file:

        old_metrics = json.load(
            file
        )

    for metric in [
        "recall_at_1",
        "recall_at_5",
        "recall_at_10",
        "mrr",
        "ndcg_at_10",
    ]:

        if metric in old_metrics:

            old_value = (
                old_metrics[metric]
            )

            new_value = (
                overall_metrics[metric]
            )

            difference = (
                new_value
                - old_value
            )

            print(
                f"{metric:15s} "
                f"old={old_value:.4f} "
                f"new={new_value:.4f} "
                f"diff={difference:+.4f}"
            )


# ============================================================
# Step 11: Manual Top-5 inspection
# ============================================================

print("\n" + "=" * 70)
print("MANUAL TOP-5 RETRIEVAL INSPECTION")
print("=" * 70)


# Select a deterministic mixture:
# first 3 Top-10 successes + first 2 Top-10 failures.

success_indices = (
    query_results_df[
        query_results_df[
            "hit_at_10"
        ] == 1
    ]
    .index
    .tolist()[
        :NUM_SUCCESS_EXAMPLES
    ]
)

failure_indices = (
    query_results_df[
        query_results_df[
            "hit_at_10"
        ] == 0
    ]
    .index
    .tolist()[
        :NUM_FAILURE_EXAMPLES
    ]
)

inspection_indices = (
    success_indices
    + failure_indices
)


inspection_lines = []


for result_index in inspection_indices:

    row = query_results_df.loc[
        result_index
    ]

    query_id = str(
        row["query_id"]
    )

    query_index = int(
        np.where(
            query_ids == query_id
        )[0][0]
    )

    relevant_docs = {
        doc_id
        for doc_id, relevance
        in qrels[query_id].items()
        if relevance > 0
    }

    ranked_indices = rankings[
        query_index
    ]

    ranked_scores = similarity_matrix[
        query_index,
        ranked_indices,
    ]


    status = (
        "SUCCESS"
        if row["hit_at_10"] == 1
        else "FAILURE"
    )


    header = (
        "\n"
        + "-" * 70
        + f"\n[{status}] Query {query_id}\n"
        + f"{row['query_text']}\n"
        + f"Best relevant rank: "
        + f"{row['best_relevant_rank']}\n"
        + f"Top-1 margin: "
        + f"{row['clean_top1_margin']:.4f}\n"
        + "Top-5 results:\n"
    )

    print(header)

    inspection_lines.append(
        header
    )


    for rank in range(5):

        doc_index = (
            ranked_indices[rank]
        )

        doc_id = (
            doc_ids[doc_index]
        )

        score = float(
            ranked_scores[rank]
        )

        relevant = (
            doc_id in relevant_docs
        )

        marker = (
            "RELEVANT"
            if relevant
            else "irrelevant"
        )

        title = (
            corpus[doc_id]
            .get("title", "")
            .strip()
        )

        text = (
            corpus[doc_id]
            .get("text", "")
            .strip()
            .replace("\n", " ")
        )

        snippet = text[:250]


        result_text = (
            f"Rank {rank + 1}\n"
            f"  Doc ID: {doc_id}\n"
            f"  Score:  {score:.4f}\n"
            f"  Label:  {marker}\n"
            f"  Title:  {title}\n"
            f"  Text:   {snippet}...\n"
        )

        print(
            result_text
        )

        inspection_lines.append(
            result_text
        )


# Save manual inspection output.
inspection_path = (
    RESULTS_DIR
    / "scifact_manual_inspection_gtr_st.txt"
)

with open(
    inspection_path,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "\n".join(
            inspection_lines
        )
    )


print(
    "\nSaved manual inspection:",
    inspection_path,
)


# ============================================================
# Finished
# ============================================================

print("\n" + "=" * 70)
print("PHASE 1 AUDIT COMPLETE")
print("=" * 70)

print(
    """
Before moving to Phase 2, inspect:

1. New Recall / MRR / NDCG metrics.
2. Old vs new metric comparison.
3. The five manually inspected Top-5 retrieval examples.

If these look reasonable, we will freeze this as the canonical
clean baseline and move to Phase 2.
"""
)