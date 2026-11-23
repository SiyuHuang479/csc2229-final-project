"""
Phase 4: SciFact document-length audit for Vec2Text evaluation.

Purpose
-------
Before choosing a fixed Vec2Text evaluation cohort, measure how long the
canonical SciFact document texts are under the same GTR tokenizer family used
by the embedding model.

This script:
1. Loads SciFact corpus.jsonl.
2. Reconstructs the document text as title + body.
3. Tokenizes with the gtr-t5-base tokenizer.
4. Records token count and whitespace word count for every document.
5. Prints useful thresholds and quantiles.
6. Saves:
       results/phase4/length_audit/scifact_length_audit.csv
       results/phase4/length_audit/length_summary.csv
       plots/phase4/scifact_token_length_histogram.png

Important
---------
The helper `build_document_text()` MUST match the text construction used in
Phase 1. If phase1_baseline.py used a different separator or preprocessing,
change only that helper before treating the audit as canonical.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transformers import AutoTokenizer


# ============================================================
# Paths / configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "scifact"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase4" / "length_audit"
PLOTS_DIR = PROJECT_ROOT / "plots" / "phase4"

TOKENIZER_NAME = "sentence-transformers/gtr-t5-base"

# Thresholds we want to inspect before choosing the evaluation cohort.
TOKEN_THRESHOLDS = [32, 64, 128, 256]


# ============================================================
# Helpers
# ============================================================

def find_corpus_path() -> Path:
    """
    Locate the BEIR SciFact corpus JSONL file.
    """

    candidates = [
        DATA_DIR / "corpus.jsonl",
        DATA_DIR / "corpus" / "corpus.jsonl",
    ]

    for path in candidates:
        if path.exists():
            return path

    matches = list(DATA_DIR.rglob("corpus.jsonl"))

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise FileNotFoundError(
            f"Could not find corpus.jsonl under {DATA_DIR}"
        )

    raise RuntimeError(
        "Found multiple corpus.jsonl files:\n"
        + "\n".join(str(path) for path in matches)
    )


def build_document_text(item: dict) -> str:
    """
    Reconstruct the document text sent into the embedding model.

    Current assumption:
        title + " " + body

    IMPORTANT:
    Verify this against src/phase1_baseline.py.
    If Phase 1 used another separator/preprocessing rule, update this helper
    so the length audit exactly matches the canonical embedding input.
    """

    title = str(item.get("title", "")).strip()
    body = str(item.get("text", "")).strip()

    return " ".join(
        part
        for part in [title, body]
        if part
    )


def load_corpus(corpus_path: Path) -> list[dict]:
    """
    Load all SciFact corpus rows.
    """

    items = []

    with corpus_path.open("r", encoding="utf-8") as file:
        for line in file:
            items.append(json.loads(line))

    return items


# ============================================================
# Main
# ============================================================

def main() -> None:

    print("=" * 72)
    print("PHASE 4 LENGTH AUDIT")
    print("=" * 72)

    corpus_path = find_corpus_path()

    print(f"\nCorpus:\n{corpus_path}")

    corpus = load_corpus(corpus_path)

    print(f"\nDocuments: {len(corpus)}")

    print(f"\nLoading tokenizer:\n{TOKENIZER_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_NAME
    )

    rows = []

    for index, item in enumerate(corpus):

        doc_id = str(
            item.get("_id", item.get("id"))
        )

        text = build_document_text(item)

        # Do not truncate here: the point is to measure the full input length.
        token_ids = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]

        token_count = len(token_ids)
        word_count = len(text.split())

        rows.append(
            {
                "doc_id": doc_id,
                "token_count": token_count,
                "word_count": word_count,
                "char_count": len(text),
                "title": str(item.get("title", "")).strip(),
            }
        )

        if (index + 1) % 1000 == 0:
            print(
                f"Processed {index + 1}/{len(corpus)} documents"
            )

    audit = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Save per-document audit
    # ========================================================

    audit_path = (
        RESULTS_DIR
        / "scifact_length_audit.csv"
    )

    audit.to_csv(
        audit_path,
        index=False,
    )

    # ========================================================
    # Summary statistics
    # ========================================================

    token_counts = audit[
        "token_count"
    ]

    quantile_levels = [
        0.05,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
    ]

    quantiles = token_counts.quantile(
        quantile_levels
    )

    print("\nToken-count quantiles:")

    for q, value in quantiles.items():
        print(
            f"  p{int(q * 100):02d}: "
            f"{value:.1f}"
        )

    print("\nThreshold counts:")

    summary_rows = []

    for threshold in TOKEN_THRESHOLDS:

        count = int(
            (token_counts <= threshold).sum()
        )

        percentage = (
            100.0
            * count
            / len(audit)
        )

        print(
            f"  <= {threshold:3d} tokens: "
            f"{count:4d} / {len(audit)} "
            f"({percentage:.2f}%)"
        )

        summary_rows.append(
            {
                "threshold_tokens": threshold,
                "num_documents": count,
                "percentage_documents": percentage,
            }
        )

    print(
        f"\nMin tokens:    {token_counts.min()}"
    )

    print(
        f"Median tokens: {token_counts.median():.1f}"
    )

    print(
        f"Mean tokens:   {token_counts.mean():.1f}"
    )

    print(
        f"Max tokens:    {token_counts.max()}"
    )

    summary = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        RESULTS_DIR
        / "length_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # ========================================================
    # Histogram
    # ========================================================

    # Clip the visual at the 99th percentile so a few extremely long
    # documents do not make the main distribution unreadable.
    plot_max = int(
        np.ceil(
            token_counts.quantile(0.99)
        )
    )

    clipped_counts = token_counts[
        token_counts <= plot_max
    ]

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        clipped_counts,
        bins=40,
    )

    for threshold in TOKEN_THRESHOLDS:
        if threshold <= plot_max:
            plt.axvline(
                threshold,
                linestyle="--",
                linewidth=1,
                label=f"{threshold} tokens",
            )

    plt.xlabel(
        "GTR tokenizer length"
    )

    plt.ylabel(
        "Number of SciFact documents"
    )

    plt.title(
        "SciFact document-length distribution"
    )

    plt.legend()

    plt.tight_layout()

    plot_path = (
        PLOTS_DIR
        / "scifact_token_length_histogram.png"
    )

    plt.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # Finish
    # ========================================================

    print("\nSaved:")
    print(audit_path)
    print(summary_path)
    print(plot_path)

    print(
        "\nNext decision:"
        "\nChoose the fixed Vec2Text evaluation cohort only after "
        "inspecting these counts."
    )


if __name__ == "__main__":
    main()
