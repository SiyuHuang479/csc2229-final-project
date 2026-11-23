"""
Phase 4B: Vec2Text empirical privacy evaluation under Gaussian noise.

This is the main empirical privacy experiment.

Evaluation cohort
-----------------
Reuse the fixed 40-document stratified cohort from:

    results/phase4/length_sensitivity/clean_reconstructions.csv

The cohort contains 10 documents from each clean length bin:

    <=128
    129-256
    257-512
    >512

Using the same documents at every sigma gives a paired comparison and avoids
changing the document distribution across noise levels.

Noise model
-----------
For each stored canonical document embedding d:

    d_noisy = d + epsilon
    epsilon ~ N(0, sigma^2 I)

No post-noise re-normalization is applied. This matches the Phase 2/3 stored
embedding noise model.

For each document x sigma, the script uses a deterministic independent Gaussian
draw generated from:

    RANDOM_SEED, document index, sigma index

so the experiment is reproducible.

Attack
------
Use the already validated GTR SentenceTransformer Vec2Text attacker with:

    num_steps = 20
    beam search disabled

Metrics
-------
For every reconstruction:
- token precision
- token recall
- token F1
- sentence BLEU
- normalized exact match

Because clean inversion quality depends strongly on document length, the script
also computes paired degradation relative to each document's clean attack:

    token_f1_drop      = clean_f1 - noisy_f1
    token_f1_retention = noisy_f1 / clean_f1

and analogous BLEU quantities.

Outputs
-------
results/phase4/vec2text/
    vec2text_reconstructions.csv
    metrics_by_sigma.csv
    metrics_by_sigma_and_length.csv

The raw reconstruction CSV is saved after every sigma so progress is not lost
if a long run is interrupted.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd

from experiment_config import RANDOM_SEED, SIGMAS
from phase4_metrics import (
    normalized_exact_match,
    sentence_bleu,
    token_precision_recall_f1,
)
from phase4_vec2text_utils import (
    choose_device,
    invert_numpy_embeddings,
    load_gtr_st_corrector,
)


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "cache"

COHORT_PATH = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "length_sensitivity"
    / "clean_reconstructions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "vec2text"
)

DOC_EMBEDDINGS_PATH = CACHE_DIR / "scifact_doc_gtr_st.npy"
DOC_IDS_PATH = CACHE_DIR / "scifact_doc_ids.npy"


# ============================================================
# Metric helper
# ============================================================

def evaluate_reconstruction(
    reference: str,
    prediction: str,
) -> dict[str, float]:
    """Compute all reconstruction metrics."""

    precision, recall, f1 = token_precision_recall_f1(
        reference,
        prediction,
    )

    return {
        "token_precision": precision,
        "token_recall": recall,
        "token_f1": f1,
        "bleu": sentence_bleu(
            reference,
            prediction,
        ),
        "exact_match": normalized_exact_match(
            reference,
            prediction,
        ),
    }


# ============================================================
# Main
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="auto",
        help="auto, mps, cuda, or cpu",
    )

    parser.add_argument(
        "--num-steps",
        type=int,
        default=20,
        help="Vec2Text correction steps.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Embeddings inverted per batch. Use 1 if MPS memory is tight.",
    )

    args = parser.parse_args()

    print("=" * 72)
    print("PHASE 4B VEC2TEXT PRIVACY EVALUATION")
    print("=" * 72)

    # --------------------------------------------------------
    # Load the frozen stratified cohort.
    # --------------------------------------------------------

    if not COHORT_PATH.exists():
        raise FileNotFoundError(
            f"Missing {COHORT_PATH}. "
            "Run phase4_clean_length_sensitivity.py first."
        )

    clean_cohort = pd.read_csv(
        COHORT_PATH,
        dtype={"doc_id": str},
    )

    required_columns = {
        "doc_id",
        "length_bin",
        "reference_text",
        "reconstruction",
        "token_precision",
        "token_recall",
        "token_f1",
        "num_steps",
    }

    missing = required_columns - set(clean_cohort.columns)

    if missing:
        raise ValueError(
            "Clean cohort is missing columns: "
            + ", ".join(sorted(missing))
        )

    if not (clean_cohort["num_steps"] == args.num_steps).all():
        raise ValueError(
            "The saved clean cohort was reconstructed with a different "
            f"num_steps than requested ({args.num_steps})."
        )

    print(
        f"\nFixed cohort: {len(clean_cohort)} documents"
    )

    print(
        clean_cohort["length_bin"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------
    # Load canonical embeddings.
    # --------------------------------------------------------

    embeddings = np.load(
        DOC_EMBEDDINGS_PATH
    ).astype(np.float32)

    doc_ids = np.load(
        DOC_IDS_PATH
    ).astype(str)

    if embeddings.shape != (
        len(doc_ids),
        768,
    ):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    doc_id_to_index = {
        doc_id: index
        for index, doc_id
        in enumerate(doc_ids)
    }

    cohort_indices = []

    for doc_id in clean_cohort["doc_id"]:
        if doc_id not in doc_id_to_index:
            raise KeyError(
                f"Document {doc_id} missing from embedding cache."
            )

        cohort_indices.append(
            doc_id_to_index[doc_id]
        )

    cohort_embeddings = embeddings[
        cohort_indices
    ]

    # --------------------------------------------------------
    # Build sigma=0 baseline rows from the already completed
    # clean length-sensitivity audit.
    # --------------------------------------------------------

    output_rows = []

    for _, row in clean_cohort.iterrows():

        reference = row["reference_text"]
        prediction = row["reconstruction"]

        # Recompute all metrics using the final shared metric functions,
        # including BLEU and exact match.
        metrics = evaluate_reconstruction(
            reference,
            prediction,
        )

        output_rows.append(
            {
                "doc_id": row["doc_id"],
                "length_bin": row["length_bin"],
                "full_token_count": row["full_token_count"],
                "reference_token_count": row["reference_token_count"],
                "sigma": 0.0,
                "noise_seed": np.nan,
                "reference_text": reference,
                "reconstruction": prediction,
                "prediction_token_count": len(
                    prediction.split()
                ),
                **metrics,
            }
        )

    # --------------------------------------------------------
    # Load attacker once.
    # --------------------------------------------------------

    device = choose_device(
        args.device
    )

    print(f"\nDevice: {device}")

    corrector = load_gtr_st_corrector(
        device
    )

    # --------------------------------------------------------
    # Run every noisy sigma.
    # --------------------------------------------------------

    for sigma_index, sigma in enumerate(SIGMAS):

        print(
            "\n"
            + "-" * 72
        )

        print(
            f"Sigma {sigma:g} "
            f"({sigma_index + 1}/{len(SIGMAS)})"
        )

        noisy_embeddings = np.empty_like(
            cohort_embeddings
        )

        noise_seeds = []

        # Independent, reproducible draw for each document x sigma.
        for local_index, (
            cache_index,
            embedding,
        ) in enumerate(
            zip(
                cohort_indices,
                cohort_embeddings,
            )
        ):

            seed_sequence = np.random.SeedSequence(
                [
                    RANDOM_SEED,
                    int(cache_index),
                    int(sigma_index),
                ]
            )

            rng = np.random.default_rng(
                seed_sequence
            )

            noise = rng.normal(
                loc=0.0,
                scale=float(sigma),
                size=embedding.shape,
            ).astype(np.float32)

            noisy_embeddings[
                local_index
            ] = embedding + noise

            # Store a readable deterministic identifier rather than trying
            # to serialize SeedSequence internal state.
            noise_seeds.append(
                f"{RANDOM_SEED}:{cache_index}:{sigma_index}"
            )

        # ----------------------------------------------------
        # Invert in small batches.
        # ----------------------------------------------------

        predictions = []

        total = len(
            noisy_embeddings
        )

        for start in range(
            0,
            total,
            args.batch_size,
        ):

            end = min(
                start + args.batch_size,
                total,
            )

            batch_predictions = invert_numpy_embeddings(
                embeddings=noisy_embeddings[
                    start:end
                ],
                corrector=corrector,
                device=device,
                num_steps=args.num_steps,
                sequence_beam_width=0,
            )

            predictions.extend(
                batch_predictions
            )

            print(
                f"  reconstructed {end}/{total}"
            )

        # ----------------------------------------------------
        # Metrics for this sigma.
        # ----------------------------------------------------

        for local_index, prediction in enumerate(
            predictions
        ):

            clean_row = clean_cohort.iloc[
                local_index
            ]

            reference = clean_row[
                "reference_text"
            ]

            metrics = evaluate_reconstruction(
                reference,
                prediction,
            )

            output_rows.append(
                {
                    "doc_id": clean_row["doc_id"],
                    "length_bin": clean_row["length_bin"],
                    "full_token_count": clean_row["full_token_count"],
                    "reference_token_count": clean_row["reference_token_count"],
                    "sigma": float(sigma),
                    "noise_seed": noise_seeds[local_index],
                    "reference_text": reference,
                    "reconstruction": prediction,
                    "prediction_token_count": len(
                        prediction.split()
                    ),
                    **metrics,
                }
            )

        # Save after each completed sigma.
        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        raw_path = (
            OUTPUT_DIR
            / "vec2text_reconstructions.csv"
        )

        pd.DataFrame(
            output_rows
        ).to_csv(
            raw_path,
            index=False,
        )

        print(
            f"  checkpoint saved: {raw_path}"
        )

    # ========================================================
    # Final paired analysis
    # ========================================================

    results = pd.DataFrame(
        output_rows
    )

    clean_metrics = (
        results[
            results["sigma"] == 0
        ][
            [
                "doc_id",
                "token_precision",
                "token_recall",
                "token_f1",
                "bleu",
                "exact_match",
            ]
        ]
        .rename(
            columns={
                "token_precision": "clean_token_precision",
                "token_recall": "clean_token_recall",
                "token_f1": "clean_token_f1",
                "bleu": "clean_bleu",
                "exact_match": "clean_exact_match",
            }
        )
    )

    results = results.merge(
        clean_metrics,
        on="doc_id",
        how="left",
        validate="many_to_one",
    )

    results["token_f1_drop"] = (
        results["clean_token_f1"]
        - results["token_f1"]
    )

    results["bleu_drop"] = (
        results["clean_bleu"]
        - results["bleu"]
    )

    results["token_f1_retention"] = np.where(
        results["clean_token_f1"] > 0,
        results["token_f1"]
        / results["clean_token_f1"],
        np.nan,
    )

    results["bleu_retention"] = np.where(
        results["clean_bleu"] > 0,
        results["bleu"]
        / results["clean_bleu"],
        np.nan,
    )

    # --------------------------------------------------------
    # Overall summary by sigma.
    # --------------------------------------------------------

    metrics_by_sigma = (
        results
        .groupby(
            "sigma",
            as_index=False,
        )
        .agg(
            num_documents=(
                "doc_id",
                "size",
            ),
            mean_token_precision=(
                "token_precision",
                "mean",
            ),
            mean_token_recall=(
                "token_recall",
                "mean",
            ),
            mean_token_f1=(
                "token_f1",
                "mean",
            ),
            mean_bleu=(
                "bleu",
                "mean",
            ),
            exact_match_rate=(
                "exact_match",
                "mean",
            ),
            mean_token_f1_drop=(
                "token_f1_drop",
                "mean",
            ),
            mean_token_f1_retention=(
                "token_f1_retention",
                "mean",
            ),
            mean_bleu_drop=(
                "bleu_drop",
                "mean",
            ),
            mean_bleu_retention=(
                "bleu_retention",
                "mean",
            ),
        )
    )

    # --------------------------------------------------------
    # Length-stratified summary.
    # --------------------------------------------------------

    metrics_by_length = (
        results
        .groupby(
            [
                "sigma",
                "length_bin",
            ],
            as_index=False,
        )
        .agg(
            num_documents=(
                "doc_id",
                "size",
            ),
            mean_token_precision=(
                "token_precision",
                "mean",
            ),
            mean_token_recall=(
                "token_recall",
                "mean",
            ),
            mean_token_f1=(
                "token_f1",
                "mean",
            ),
            mean_bleu=(
                "bleu",
                "mean",
            ),
            mean_token_f1_drop=(
                "token_f1_drop",
                "mean",
            ),
            mean_token_f1_retention=(
                "token_f1_retention",
                "mean",
            ),
        )
    )

    # --------------------------------------------------------
    # Save final outputs.
    # --------------------------------------------------------

    raw_path = (
        OUTPUT_DIR
        / "vec2text_reconstructions.csv"
    )

    overall_path = (
        OUTPUT_DIR
        / "metrics_by_sigma.csv"
    )

    length_path = (
        OUTPUT_DIR
        / "metrics_by_sigma_and_length.csv"
    )

    results.to_csv(
        raw_path,
        index=False,
    )

    metrics_by_sigma.to_csv(
        overall_path,
        index=False,
    )

    metrics_by_length.to_csv(
        length_path,
        index=False,
    )

    # --------------------------------------------------------
    # Terminal summary.
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("PHASE 4B VEC2TEXT EVALUATION COMPLETE")
    print("=" * 72)

    print(
        "\nOverall privacy metrics by sigma:"
    )

    print(
        metrics_by_sigma[
            [
                "sigma",
                "mean_token_precision",
                "mean_token_recall",
                "mean_token_f1",
                "mean_bleu",
                "mean_token_f1_retention",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nSaved:")
    print(raw_path)
    print(overall_path)
    print(length_path)


if __name__ == "__main__":
    main()
