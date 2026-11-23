"""
Phase 4: clean Vec2Text inversion sensitivity to document length.

Purpose
-------
The SciFact length audit showed that the corpus is much longer than expected:
there are no documents <=64 GTR tokens, and only a small number <=128 tokens.

Before choosing the final noisy-inversion evaluation cohort, this script tests
how CLEAN Vec2Text inversion quality changes with document length.

It samples a fixed number of documents from four length groups:

    <=128
    129-256
    257-512
    >512

and runs the SAME clean Vec2Text attacker on each group.

Why this matters
----------------
If clean inversion quality is already near zero for long documents, then a
low noisy-inversion score on those documents would not demonstrate privacy
gain from Gaussian noise; it would mostly reflect an attacker floor effect.

For documents longer than the GTR tokenizer/model limit, the reference text
used for metric calculation is truncated to the same maximum token length.
This makes the evaluation reference correspond more closely to the text that
could actually influence the stored embedding.

Outputs
-------
results/phase4/length_sensitivity/
    clean_reconstructions.csv
    summary_by_length_bin.csv

plots/phase4/
    clean_token_f1_by_length_bin.png
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

# Let unsupported Apple-MPS operations fall back to CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from phase4_vec2text_utils import (
    choose_device,
    invert_numpy_embeddings,
    load_gtr_st_corrector,
)


# ============================================================
# Paths / configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "scifact"
CACHE_DIR = PROJECT_ROOT / "cache"

LENGTH_AUDIT_PATH = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "length_audit"
    / "scifact_length_audit.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "length_sensitivity"
)

PLOTS_DIR = (
    PROJECT_ROOT
    / "plots"
    / "phase4"
)

DOC_EMBEDDINGS_PATH = (
    CACHE_DIR
    / "scifact_doc_gtr_st.npy"
)

DOC_IDS_PATH = (
    CACHE_DIR
    / "scifact_doc_ids.npy"
)

TOKENIZER_NAME = "sentence-transformers/gtr-t5-base"

RANDOM_SEED = 42


# ============================================================
# Helpers: corpus / text construction
# ============================================================

def find_corpus_path() -> Path:
    """Locate SciFact corpus.jsonl."""

    candidates = [
        DATA_DIR / "corpus.jsonl",
        DATA_DIR / "corpus" / "corpus.jsonl",
    ]

    for path in candidates:
        if path.exists():
            return path

    matches = list(
        DATA_DIR.rglob("corpus.jsonl")
    )

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise FileNotFoundError(
            f"Could not find corpus.jsonl under {DATA_DIR}"
        )

    raise RuntimeError(
        "Found multiple corpus.jsonl files:\n"
        + "\n".join(
            str(path)
            for path in matches
        )
    )


def load_corpus(
    corpus_path: Path,
) -> dict[str, dict]:
    """Load SciFact corpus keyed by document ID."""

    corpus = {}

    with corpus_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:
            item = json.loads(line)

            doc_id = str(
                item.get(
                    "_id",
                    item.get("id"),
                )
            )

            corpus[doc_id] = item

    return corpus


def build_document_text(
    item: dict,
) -> str:
    """
    EXACTLY match Phase 1 document text construction:

        title + " " + body

    when a title exists; otherwise body only.
    """

    title = str(
        item.get("title", "")
    ).strip()

    text = str(
        item.get("text", "")
    ).strip()

    if title:
        return f"{title} {text}"

    return text


# ============================================================
# Helpers: metric
# ============================================================

TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def normalize_tokens(
    text: str,
) -> list[str]:
    """
    Simple word-level normalization for diagnostic Token F1.

    This is intentionally lightweight:
    - lowercase
    - keep alphanumeric/word tokens
    - ignore punctuation

    The final Phase 4 evaluator can reuse the same rule so clean/noisy
    comparisons are consistent.
    """

    return TOKEN_PATTERN.findall(
        text.lower()
    )


def token_f1(
    reference: str,
    prediction: str,
) -> tuple[float, float, float]:
    """
    Bag-of-token precision, recall, and F1.

    Duplicate tokens are counted through Counter intersection.
    """

    ref_tokens = normalize_tokens(
        reference
    )

    pred_tokens = normalize_tokens(
        prediction
    )

    if not ref_tokens and not pred_tokens:
        return 1.0, 1.0, 1.0

    if not ref_tokens or not pred_tokens:
        return 0.0, 0.0, 0.0

    ref_counter = Counter(
        ref_tokens
    )

    pred_counter = Counter(
        pred_tokens
    )

    overlap = sum(
        (
            ref_counter
            & pred_counter
        ).values()
    )

    precision = (
        overlap
        / len(pred_tokens)
    )

    recall = (
        overlap
        / len(ref_tokens)
    )

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (
            2
            * precision
            * recall
            / (
                precision
                + recall
            )
        )

    return (
        float(precision),
        float(recall),
        float(f1),
    )


# ============================================================
# Helpers: length bins
# ============================================================

def length_bin(
    token_count: int,
) -> str:
    """Assign one of the four audit bins."""

    if token_count <= 128:
        return "<=128"

    if token_count <= 256:
        return "129-256"

    if token_count <= 512:
        return "257-512"

    return ">512"


BIN_ORDER = [
    "<=128",
    "129-256",
    "257-512",
    ">512",
]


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
        "--samples-per-bin",
        type=int,
        default=10,
        help=(
            "Number of deterministic clean documents "
            "sampled from each length bin."
        ),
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
        default=1,
        help=(
            "Number of embeddings inverted together. "
            "Keep small on Apple MPS."
        ),
    )

    args = parser.parse_args()

    print("=" * 72)
    print("PHASE 4 CLEAN LENGTH-SENSITIVITY AUDIT")
    print("=" * 72)

    # --------------------------------------------------------
    # Load length audit
    # --------------------------------------------------------

    if not LENGTH_AUDIT_PATH.exists():
        raise FileNotFoundError(
            f"Missing {LENGTH_AUDIT_PATH}. "
            "Run src/phase4_length_audit.py first."
        )

    audit = pd.read_csv(
        LENGTH_AUDIT_PATH,
        dtype={"doc_id": str},
    )

    audit["length_bin"] = audit[
        "token_count"
    ].apply(length_bin)

    print(
        "\nAvailable documents by length bin:"
    )

    print(
        audit[
            "length_bin"
        ]
        .value_counts()
        .reindex(BIN_ORDER)
        .fillna(0)
        .astype(int)
        .to_string()
    )

    # --------------------------------------------------------
    # Fixed deterministic sample from each bin
    # --------------------------------------------------------

    sampled_parts = []

    for bin_index, bin_name in enumerate(
        BIN_ORDER
    ):

        group = audit[
            audit["length_bin"]
            == bin_name
        ]

        n = min(
            args.samples_per_bin,
            len(group),
        )

        if n == 0:
            continue

        sample = group.sample(
            n=n,
            random_state=(
                RANDOM_SEED
                + bin_index
            ),
        ).copy()

        sampled_parts.append(
            sample
        )

    sampled = pd.concat(
        sampled_parts,
        ignore_index=True,
    )

    print(
        f"\nSelected {len(sampled)} documents "
        f"({args.samples_per_bin} requested per bin)."
    )

    # --------------------------------------------------------
    # Load canonical cached embeddings / IDs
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
            "Unexpected embedding shape: "
            f"{embeddings.shape}"
        )

    doc_id_to_index = {
        doc_id: index
        for index, doc_id
        in enumerate(doc_ids)
    }

    # --------------------------------------------------------
    # Load corpus + tokenizer
    # --------------------------------------------------------

    corpus_path = find_corpus_path()

    corpus = load_corpus(
        corpus_path
    )

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_NAME
    )

    # The tokenizer warning from the length audit shows a 512-token
    # maximum for this model. Use the tokenizer's own configured value.
    model_max_length = int(
        tokenizer.model_max_length
    )

    # Hugging Face sometimes uses an enormous sentinel integer when there
    # is no meaningful maximum. That is not the case for GTR here, but
    # protect against it anyway.
    if model_max_length > 100_000:
        raise ValueError(
            "Tokenizer model_max_length is not a usable finite value: "
            f"{model_max_length}. Verify the Phase 1 model limit manually."
        )

    print(
        f"\nTokenizer/model maximum length: "
        f"{model_max_length}"
    )

    # --------------------------------------------------------
    # Build exact evaluation references
    # --------------------------------------------------------

    prepared_rows = []

    embedding_rows = []

    for _, row in sampled.iterrows():

        doc_id = str(
            row["doc_id"]
        )

        if doc_id not in doc_id_to_index:
            raise KeyError(
                f"Document {doc_id} missing from embedding cache."
            )

        item = corpus[
            doc_id
        ]

        raw_text = build_document_text(
            item
        )

        # Tokenize exactly to the model input limit.
        encoded = tokenizer(
            raw_text,
            add_special_tokens=True,
            truncation=True,
            max_length=model_max_length,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]

        # Decode the actually retained tokens into a text reference.
        #
        # This avoids scoring Vec2Text against material beyond the token
        # limit that could not have influenced the stored embedding.
        reference_text = tokenizer.decode(
            encoded,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        cache_index = doc_id_to_index[
            doc_id
        ]

        embedding_rows.append(
            embeddings[
                cache_index
            ]
        )

        prepared_rows.append(
            {
                "doc_id": doc_id,
                "length_bin": row[
                    "length_bin"
                ],
                "full_token_count": int(
                    row["token_count"]
                ),
                "reference_token_count": len(
                    normalize_tokens(
                        reference_text
                    )
                ),
                "was_truncated": bool(
                    row["token_count"]
                    > model_max_length
                ),
                "reference_text": reference_text,
            }
        )

    selected_embeddings = np.stack(
        embedding_rows,
        axis=0,
    )

    # --------------------------------------------------------
    # Load attacker once
    # --------------------------------------------------------

    device = choose_device(
        args.device
    )

    print(
        f"\nDevice: {device}"
    )

    corrector = load_gtr_st_corrector(
        device
    )

    # --------------------------------------------------------
    # Invert in small batches
    # --------------------------------------------------------

    reconstructions = []

    total = len(
        selected_embeddings
    )

    for start in range(
        0,
        total,
        args.batch_size,
    ):

        end = min(
            start
            + args.batch_size,
            total,
        )

        batch_embeddings = (
            selected_embeddings[
                start:end
            ]
        )

        batch_predictions = (
            invert_numpy_embeddings(
                embeddings=batch_embeddings,
                corrector=corrector,
                device=device,
                num_steps=args.num_steps,
                sequence_beam_width=0,
            )
        )

        reconstructions.extend(
            batch_predictions
        )

        print(
            f"Reconstructed "
            f"{end}/{total}"
        )

    # --------------------------------------------------------
    # Compute clean diagnostic metrics
    # --------------------------------------------------------

    output_rows = []

    for info, prediction in zip(
        prepared_rows,
        reconstructions,
    ):

        precision, recall, f1 = (
            token_f1(
                info[
                    "reference_text"
                ],
                prediction,
            )
        )

        output_rows.append(
            {
                **info,
                "reconstruction": prediction,
                "prediction_token_count": len(
                    normalize_tokens(
                        prediction
                    )
                ),
                "token_precision": precision,
                "token_recall": recall,
                "token_f1": f1,
                "num_steps": args.num_steps,
                "device": str(device),
            }
        )

    results = pd.DataFrame(
        output_rows
    )

    # Keep bin order stable in summaries / plots.
    results["length_bin"] = pd.Categorical(
        results["length_bin"],
        categories=BIN_ORDER,
        ordered=True,
    )

    # --------------------------------------------------------
    # Summary by length bin
    # --------------------------------------------------------

    summary = (
        results
        .groupby(
            "length_bin",
            observed=True,
        )
        .agg(
            num_documents=(
                "doc_id",
                "size",
            ),
            mean_full_token_count=(
                "full_token_count",
                "mean",
            ),
            mean_reference_token_count=(
                "reference_token_count",
                "mean",
            ),
            mean_prediction_token_count=(
                "prediction_token_count",
                "mean",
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
            median_token_f1=(
                "token_f1",
                "median",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    recon_path = (
        OUTPUT_DIR
        / "clean_reconstructions.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / "summary_by_length_bin.csv"
    )

    results.to_csv(
        recon_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # Plot clean Token F1 by length bin
    # --------------------------------------------------------

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        summary[
            "length_bin"
        ].astype(str),
        summary[
            "mean_token_f1"
        ],
        marker="o",
    )

    plt.xlabel(
        "Full document GTR-token length bin"
    )

    plt.ylabel(
        "Mean clean Vec2Text Token F1"
    )

    plt.title(
        "Clean Vec2Text inversion quality vs document length"
    )

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plot_path = (
        PLOTS_DIR
        / "clean_token_f1_by_length_bin.png"
    )

    plt.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Terminal summary
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("CLEAN LENGTH-SENSITIVITY AUDIT COMPLETE")
    print("=" * 72)

    print(
        "\nSummary by length bin:"
    )

    print(
        summary[
            [
                "length_bin",
                "num_documents",
                "mean_full_token_count",
                "mean_prediction_token_count",
                "mean_token_precision",
                "mean_token_recall",
                "mean_token_f1",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nSaved:")
    print(recon_path)
    print(summary_path)
    print(plot_path)

    print(
        "\nNext decision:"
        "\nUse the clean F1-by-length result to choose a final fixed "
        "Vec2Text cohort before adding Gaussian noise."
    )


if __name__ == "__main__":
    main()
