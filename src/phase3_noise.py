"""
Phase 3: Empirical Gaussian-noise retrieval experiment for SciFact.

Goal
----
Phase 2 predicts how fragile each query should be under Gaussian noise.
Phase 3 tests those predictions empirically using Monte Carlo simulation.

Noise model
-----------
Stored document embeddings are perturbed as:

    d'_j = d_j + epsilon_j

where:

    epsilon_j ~ N(0, sigma^2 I)

The query embedding remains clean and unit-normalized.

No post-noise re-normalization is performed.

For a fixed query q:

    q^T d'_j
    =
    q^T d_j + q^T epsilon_j

Because q is unit-normalized:

    q^T epsilon_j ~ N(0, sigma^2)

Therefore, for ONE FIXED QUERY, adding Gaussian noise directly
to the clean query-document scores is exactly equivalent in
distribution to adding Gaussian noise to the stored document
embeddings and then computing the inner product.

This means Phase 3 can efficiently simulate:

    noisy_score_j
    =
    clean_score_j + N(0, sigma^2)

without repeatedly constructing 768-dimensional noisy embeddings.

Main empirical failure definition
---------------------------------

For Top-k:

    fail@k
    =
    no relevant document remains in Top-k

The main robustness analysis should later consider only queries
that were clean successes at the corresponding k:

    clean_success_at_k == 1

Queries that already fail in the clean setting are retained in
the output, but their failures should not be interpreted as
Gaussian-noise-induced failures.

Outputs
-------

results/scifact_noise_query.csv
    One row per query x sigma.

results/scifact_noise_metrics.csv
    One row per sigma containing expected dataset-level metrics.

Important statistical note
--------------------------

The score-level simulation gives the correct marginal noise
distribution for each individual query.

It does not preserve the cross-query correlation that would occur
if all queries were evaluated against the same single realization
of a noisy document index.

This is appropriate for our main goals:

    - per-query empirical failure probability
    - expected retrieval performance averaged over queries

but should not later be used to estimate confidence intervals that
depend on cross-query correlations within one shared noisy index.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiment_config import (
    CACHE_DIR,
    DATASET_NAME,
    DATA_DIR,
    NUM_TRIALS,
    RANDOM_SEED,
    RESULTS_DIR,
    SIGMAS,
    TOP_K_VALUES,
    TRIAL_BATCH_SIZE,
)


# ============================================================
# Constants
# ============================================================

MAX_K = max(TOP_K_VALUES)


# Discount values for NDCG@10:
#
# rank 1 -> 1 / log2(2)
# rank 2 -> 1 / log2(3)
# ...
NDCG_DISCOUNTS = (
    1.0
    / np.log2(
        np.arange(
            2,
            MAX_K + 2,
        )
    )
)


# ============================================================
# Helper functions
# ============================================================

def dcg_from_grades(
    grades: np.ndarray,
) -> np.ndarray:
    """
    Compute Discounted Cumulative Gain.

    Parameters
    ----------
    grades:
        Can be either:

            (k,)

        or:

            (num_trials, k)

    Returns
    -------
    One DCG value or one DCG value per trial.
    """

    gains = (
        np.power(
            2.0,
            grades,
        )
        - 1.0
    )

    discounts = NDCG_DISCOUNTS[
        : grades.shape[-1]
    ]

    return (
        gains
        * discounts
    ).sum(axis=-1)


def get_top_k_indices(
    score_matrix: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Return sorted Top-k document indices for every trial.

    Parameters
    ----------
    score_matrix:
        Shape:

            (num_trials, num_documents)

    k:
        Number of documents to retrieve.

    Returns
    -------
    Array with shape:

        (num_trials, k)

    containing document indices sorted from highest score
    to lowest score.

    Why use np.argpartition?
    ------------------------
    We do NOT need to fully sort all 5,183 documents.

    Instead:

        1. Find the unordered Top-k set.
        2. Sort only those k documents.

    This is significantly cheaper than a full ranking for every
    Monte Carlo trial.
    """

    num_docs = score_matrix.shape[1]

    # Unordered Top-k candidates.
    top_indices = np.argpartition(
        score_matrix,
        kth=num_docs - k,
        axis=1,
    )[:, -k:]


    # Get scores only for those candidates.
    top_scores = np.take_along_axis(
        score_matrix,
        top_indices,
        axis=1,
    )


    # Sort Top-k candidates from highest to lowest.
    order = np.argsort(
        -top_scores,
        axis=1,
    )


    return np.take_along_axis(
        top_indices,
        order,
        axis=1,
    )


# ============================================================
# Load Phase 1 outputs
# ============================================================

print("Loading Phase 1 outputs...")


similarity_matrix = np.load(
    CACHE_DIR
    / "scifact_similarity_matrix_gtr_st.npy"
).astype(np.float64)


query_ids = np.load(
    CACHE_DIR
    / "scifact_query_ids.npy"
).astype(str)


doc_ids = np.load(
    CACHE_DIR
    / "scifact_doc_ids.npy"
).astype(str)


assert similarity_matrix.shape == (
    len(query_ids),
    len(doc_ids),
)


num_docs = len(doc_ids)


doc_id_to_index = {
    doc_id: index
    for index, doc_id
    in enumerate(doc_ids)
}


# ============================================================
# Load SciFact qrels
# ============================================================

qrels_table = pd.read_csv(
    DATA_DIR
    / DATASET_NAME
    / "qrels"
    / "test.tsv",
    sep="\t",
    dtype={
        "query-id": str,
        "corpus-id": str,
    },
)


# Only positive relevance labels count as relevant.
qrels_table = qrels_table[
    qrels_table["score"] > 0
].copy()


# ------------------------------------------------------------
# Query -> relevant document indices
# ------------------------------------------------------------

relevant_indices_by_query = {
    query_id: np.array(
        [
            doc_id_to_index[doc_id]
            for doc_id
            in group["corpus-id"]
        ],
        dtype=np.int32,
    )
    for query_id, group
    in qrels_table.groupby(
        "query-id"
    )
}


# ------------------------------------------------------------
# Query -> relevance grades
#
# SciFact mostly uses binary relevance, but keeping the actual
# qrel score lets NDCG support graded relevance correctly.
# ------------------------------------------------------------

relevant_grades_by_query = {
    query_id: group[
        "score"
    ].to_numpy(
        dtype=np.float64
    )
    for query_id, group
    in qrels_table.groupby(
        "query-id"
    )
}


# ============================================================
# Load Phase 2 geometry
# ============================================================

geometry_path = (
    RESULTS_DIR
    / "scifact_query_geometry.csv"
)


if not geometry_path.exists():

    raise FileNotFoundError(
        f"Missing {geometry_path}.\n"
        "Run src/phase2_geometry.py first."
    )


geometry = pd.read_csv(
    geometry_path,
    dtype={
        "query_id": str,
    },
)


# ============================================================
# Verify Phase 2 and Phase 3 use identical sigma grids
# ============================================================

geometry_sigmas = np.sort(
    geometry[
        "sigma"
    ].unique()
)


configured_sigmas = np.array(
    SIGMAS,
    dtype=np.float64,
)


if (
    len(geometry_sigmas)
    != len(configured_sigmas)
    or not np.allclose(
        geometry_sigmas,
        configured_sigmas,
        atol=1e-12,
    )
):

    raise ValueError(
        "Phase 2 and Phase 3 sigma grids do not match.\n"
        f"Phase 2: {geometry_sigmas.tolist()}\n"
        f"Config:  {configured_sigmas.tolist()}"
    )


# Phase 2 repeats clean information once per sigma.
# Keep one row per query.
clean_geometry = (
    geometry
    .drop_duplicates(
        "query_id"
    )
    .set_index(
        "query_id"
    )
)


# ============================================================
# Start Monte Carlo experiment
# ============================================================

print(
    f"\nRunning Phase 3:"
    f"\n  Queries: {len(query_ids)}"
    f"\n  Sigmas:  {len(SIGMAS)}"
    f"\n  Trials:  {NUM_TRIALS} per query/sigma"
)


query_rows = []


# ============================================================
# Process every query
# ============================================================

for query_index, query_id in enumerate(
    query_ids
):

    relevant_indices = (
        relevant_indices_by_query.get(
            query_id
        )
    )


    if (
        relevant_indices is None
        or len(relevant_indices) == 0
    ):
        continue


    clean_scores = similarity_matrix[
        query_index
    ]


    num_relevant = len(
        relevant_indices
    )


    # ========================================================
    # Build relevance information once for this query
    # ========================================================

    relevant_mask = np.zeros(
        num_docs,
        dtype=bool,
    )


    relevant_mask[
        relevant_indices
    ] = True


    irrelevant_mask = (
        ~relevant_mask
    )


    # Full document relevance-grade vector.
    relevance_grades = np.zeros(
        num_docs,
        dtype=np.float64,
    )


    relevance_grades[
        relevant_indices
    ] = relevant_grades_by_query[
        query_id
    ]


    # ========================================================
    # Ideal DCG@10
    # ========================================================

    ideal_grades = np.sort(
        relevant_grades_by_query[
            query_id
        ]
    )[::-1][:MAX_K]


    ideal_dcg = float(
        dcg_from_grades(
            ideal_grades
        )
    )


    # ========================================================
    # Clean-success indicators from Phase 2
    # ========================================================

    if query_id not in clean_geometry.index:

        raise KeyError(
            f"Query {query_id} is missing "
            "from Phase 2 geometry."
        )


    clean_row = clean_geometry.loc[
        query_id
    ]


    clean_success = {
        k: int(
            clean_row[
                f"clean_success_at_{k}"
            ]
        )
        for k in TOP_K_VALUES
    }


    # ========================================================
    # Run each sigma
    # ========================================================

    for sigma_index, sigma in enumerate(
        SIGMAS
    ):

        # ----------------------------------------------------
        # Deterministic random stream for query x sigma.
        #
        # This makes results reproducible.
        # ----------------------------------------------------

        seed_sequence = (
            np.random.SeedSequence(
                [
                    RANDOM_SEED,
                    query_index,
                    sigma_index,
                ]
            )
        )


        rng = np.random.default_rng(
            seed_sequence
        )


        # ====================================================
        # Accumulators
        # ====================================================

        fail_count = {
            k: 0
            for k in TOP_K_VALUES
        }


        recall_sum = {
            k: 0.0
            for k in TOP_K_VALUES
        }


        hit_sum = {
            k: 0.0
            for k in TOP_K_VALUES
        }


        rr10_sum = 0.0

        ndcg10_sum = 0.0

        best_relevant_rank_sum = 0.0


        completed_trials = 0


        # ====================================================
        # Process Monte Carlo trials in batches
        # ====================================================

        while (
            completed_trials
            < NUM_TRIALS
        ):

            batch_size = min(
                TRIAL_BATCH_SIZE,
                NUM_TRIALS
                - completed_trials,
            )


            # ------------------------------------------------
            # Gaussian score perturbation.
            #
            # For this fixed query:
            #
            # q^T epsilon_j ~ N(0, sigma^2)
            #
            # Therefore:
            #
            # noisy_score
            # =
            # clean_score + N(0, sigma^2)
            # ------------------------------------------------

            noise = rng.normal(
                loc=0.0,
                scale=sigma,
                size=(
                    batch_size,
                    num_docs,
                ),
            )


            noisy_scores = (
                clean_scores[
                    None,
                    :
                ]
                + noise
            )


            # =================================================
            # Exact best-relevant rank
            # =================================================

            # For every trial, find the highest-scoring
            # relevant document.
            best_relevant_scores = (
                noisy_scores[
                    :,
                    relevant_indices,
                ]
                .max(
                    axis=1
                )
            )


            # Count how many irrelevant documents have scores
            # above the best relevant document.
            num_irrelevant_above = (
                noisy_scores[
                    :,
                    irrelevant_mask,
                ]
                >
                best_relevant_scores[
                    :,
                    None,
                ]
            ).sum(
                axis=1
            )


            # Best relevant rank:
            #
            # rank = 1 + number of irrelevant docs above it
            best_relevant_ranks = (
                1
                + num_irrelevant_above
            )


            best_relevant_rank_sum += float(
                best_relevant_ranks.sum()
            )


            # ------------------------------------------------
            # Failure@k
            #
            # If the best relevant document is below rank k,
            # then NO relevant document is in Top-k.
            # ------------------------------------------------

            for k in TOP_K_VALUES:

                fail_count[k] += int(
                    (
                        best_relevant_ranks
                        > k
                    ).sum()
                )


            # =================================================
            # Retrieve noisy Top-10
            # =================================================

            top_indices = get_top_k_indices(
                noisy_scores,
                MAX_K,
            )


            # True/False relevance for each retrieved document.
            top_is_relevant = relevant_mask[
                top_indices
            ]


            # Graded relevance values for NDCG.
            top_grades = relevance_grades[
                top_indices
            ]


            # =================================================
            # Recall@k and Hit@k
            # =================================================

            for k in TOP_K_VALUES:

                relevant_in_top_k = (
                    top_is_relevant[
                        :,
                        :k,
                    ]
                    .sum(
                        axis=1
                    )
                )


                recall_sum[k] += float(
                    (
                        relevant_in_top_k
                        / num_relevant
                    ).sum()
                )


                hit_sum[k] += float(
                    (
                        relevant_in_top_k
                        > 0
                    ).sum()
                )


            # =================================================
            # MRR@10
            # =================================================

            has_relevant = (
                top_is_relevant.any(
                    axis=1
                )
            )


            # np.argmax returns 0 even if a row contains no True,
            # so we use has_relevant to zero those cases out.
            first_relevant_rank = (
                np.argmax(
                    top_is_relevant,
                    axis=1,
                )
                + 1
            )


            reciprocal_ranks = np.where(
                has_relevant,
                1.0
                / first_relevant_rank,
                0.0,
            )


            rr10_sum += float(
                reciprocal_ranks.sum()
            )


            # =================================================
            # NDCG@10
            # =================================================

            dcg_values = dcg_from_grades(
                top_grades
            )


            if ideal_dcg > 0:

                ndcg_values = (
                    dcg_values
                    / ideal_dcg
                )

            else:

                ndcg_values = np.zeros(
                    batch_size,
                    dtype=np.float64,
                )


            ndcg10_sum += float(
                ndcg_values.sum()
            )


            completed_trials += (
                batch_size
            )


        # ====================================================
        # Store one query x sigma result
        # ====================================================

        row = {
            "query_id":
                query_id,

            "sigma":
                sigma,

            "num_trials":
                NUM_TRIALS,

            "num_relevant_docs":
                num_relevant,

            "mean_best_relevant_rank":
                (
                    best_relevant_rank_sum
                    / NUM_TRIALS
                ),

            "mean_mrr_at_10":
                (
                    rr10_sum
                    / NUM_TRIALS
                ),

            "mean_ndcg_at_10":
                (
                    ndcg10_sum
                    / NUM_TRIALS
                ),
        }


        for k in TOP_K_VALUES:

            row[
                f"clean_success_at_{k}"
            ] = clean_success[k]


            # Empirical probability that NO relevant
            # document appears in Top-k.
            row[
                f"p_fail_at_{k}"
            ] = (
                fail_count[k]
                / NUM_TRIALS
            )


            row[
                f"mean_recall_at_{k}"
            ] = (
                recall_sum[k]
                / NUM_TRIALS
            )


            row[
                f"mean_hit_at_{k}"
            ] = (
                hit_sum[k]
                / NUM_TRIALS
            )


        query_rows.append(
            row
        )


    # --------------------------------------------------------
    # Lightweight progress output.
    # --------------------------------------------------------

    if (
        (query_index + 1) % 25 == 0
        or query_index
        == len(query_ids) - 1
    ):

        print(
            f"Processed "
            f"{query_index + 1}"
            f"/{len(query_ids)} queries"
        )


# ============================================================
# Save query-level results
# ============================================================

query_results = pd.DataFrame(
    query_rows
)


RESULTS_DIR.mkdir(
    exist_ok=True
)


query_output_path = (
    RESULTS_DIR
    / "scifact_noise_query.csv"
)


query_results.to_csv(
    query_output_path,
    index=False,
)


# ============================================================
# Compute system-level expected metrics
# ============================================================

system_rows = []


for sigma in SIGMAS:

    sigma_rows = query_results[
        np.isclose(
            query_results[
                "sigma"
            ],
            sigma,
        )
    ]


    row = {
        "sigma":
            sigma,

        "num_trials":
            NUM_TRIALS,

        "num_queries":
            len(
                sigma_rows
            ),

        "mean_mrr_at_10":
            float(
                sigma_rows[
                    "mean_mrr_at_10"
                ].mean()
            ),

        "mean_ndcg_at_10":
            float(
                sigma_rows[
                    "mean_ndcg_at_10"
                ].mean()
            ),
    }


    for k in TOP_K_VALUES:

        row[
            f"mean_recall_at_{k}"
        ] = float(
            sigma_rows[
                f"mean_recall_at_{k}"
            ].mean()
        )


        row[
            f"mean_hit_at_{k}"
        ] = float(
            sigma_rows[
                f"mean_hit_at_{k}"
            ].mean()
        )


        # ----------------------------------------------------
        # Main robustness quantity.
        #
        # Only queries that were successful BEFORE adding
        # noise belong to the noise-induced failure cohort.
        # ----------------------------------------------------

        clean_cohort = sigma_rows[
            sigma_rows[
                f"clean_success_at_{k}"
            ]
            == 1
        ]


        row[
            f"mean_p_fail_clean_cohort_at_{k}"
        ] = float(
            clean_cohort[
                f"p_fail_at_{k}"
            ].mean()
        )


        row[
            f"num_clean_success_at_{k}"
        ] = len(
            clean_cohort
        )


    system_rows.append(
        row
    )


system_results = pd.DataFrame(
    system_rows
)


system_output_path = (
    RESULTS_DIR
    / "scifact_noise_metrics.csv"
)


system_results.to_csv(
    system_output_path,
    index=False,
)


# ============================================================
# Final summary
# ============================================================

print(
    "\n"
    + "=" * 72
)

print(
    "PHASE 3 PILOT COMPLETE"
)

print(
    "=" * 72
)


print(
    f"Query-level rows: "
    f"{len(query_results)} "
    f"({len(query_ids)} queries "
    f"x {len(SIGMAS)} sigmas)"
)


print(
    f"Trials per query/sigma: "
    f"{NUM_TRIALS}"
)


print(
    "\nTop-10 summary:"
)


print(
    system_results[
        [
            "sigma",
            "mean_hit_at_10",
            "mean_ndcg_at_10",
            "mean_p_fail_clean_cohort_at_10",
        ]
    ]
    .round(4)
    .to_string(
        index=False
    )
)


print(
    "\nSaved:"
)

print(
    query_output_path
)

print(
    system_output_path
)


print(
    "\nNext analysis:"
    "\nCompare Phase 3 p_fail_at_10 with "
    "Phase 2 p_boundary_10 for "
    "clean_success_at_10 == 1."
)