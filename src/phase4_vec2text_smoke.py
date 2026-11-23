"""
Phase 4 Vec2Text smoke test.

Purpose
-------
Before running a large privacy experiment, verify that the pretrained
SentenceTransformer-GTR Vec2Text attacker can invert THIS PROJECT'S canonical
cached document embeddings.

This script:
1. Loads a few canonical GTR document embeddings from Phase 1.
2. Checks that they are 768-D and approximately unit-normalized.
3. Loads the GTR SentenceTransformer-specific Vec2Text inversion/corrector.
4. Reconstructs text from the CLEAN cached embeddings.
5. Prints originals and reconstructions for manual inspection.
6. Saves results to:
       results/phase4/smoke/vec2text_smoke.csv

This is intentionally a CLEAN-embedding test only.
Do not add Gaussian noise until this pipeline works.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

# Let PyTorch fall back to CPU for unsupported Apple MPS operations.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

from phase4_vec2text_utils import (
    choose_device,
    invert_numpy_embeddings,
    load_gtr_st_corrector,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "cache"
DATA_DIR = PROJECT_ROOT / "data" / "scifact"
OUTPUT_DIR = PROJECT_ROOT / "results" / "phase4" / "smoke"

DOC_EMBEDDINGS_PATH = CACHE_DIR / "scifact_doc_gtr_st.npy"
DOC_IDS_PATH = CACHE_DIR / "scifact_doc_ids.npy"


def find_corpus_path() -> Path:
    """Locate the BEIR SciFact corpus JSONL file."""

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
            f"Could not find SciFact corpus.jsonl under {DATA_DIR}."
        )

    raise RuntimeError(
        "Found multiple corpus.jsonl files:\n"
        + "\n".join(str(path) for path in matches)
    )


def load_corpus(corpus_path: Path) -> dict[str, dict]:
    """Read the BEIR corpus into a dictionary keyed by document ID."""

    corpus = {}

    with corpus_path.open("r", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            doc_id = str(item.get("_id", item.get("id")))
            corpus[doc_id] = item

    return corpus


def readable_reference(item: dict) -> str:
    """
    Join title and body for manual inspection.

    Before final metric computation, verify the exact text construction against
    phase1_baseline.py. This display string is only for the smoke test.
    """

    title = str(item.get("title", "")).strip()
    text = str(item.get("text", "")).strip()

    return " ".join(part for part in [title, text] if part)


def choose_sample_indices(
    doc_ids: np.ndarray,
    corpus: dict[str, dict],
    num_samples: int,
) -> list[int]:
    """Pick deterministic, moderately short documents for easy inspection."""

    chosen = []

    # Prefer short examples because the smoke test is about compatibility,
    # not measuring final attack strength.
    for index, doc_id in enumerate(doc_ids):
        item = corpus.get(str(doc_id))

        if item is None:
            continue

        reference = readable_reference(item)
        word_count = len(reference.split())

        if 8 <= word_count <= 40:
            chosen.append(index)

        if len(chosen) == num_samples:
            return chosen

    # Fallback to any non-empty document.
    for index, doc_id in enumerate(doc_ids):
        if index in chosen:
            continue

        item = corpus.get(str(doc_id))

        if item is None:
            continue

        if readable_reference(item):
            chosen.append(index)

        if len(chosen) == num_samples:
            return chosen

    raise RuntimeError(f"Could not find {num_samples} usable documents.")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="auto",
        help="auto, mps, cuda, or cpu",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=5,
        help="Keep small for the smoke test; use more steps later.",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=0,
        help="0 disables sequence-level beam search.",
    )

    args = parser.parse_args()

    print("=" * 72)
    print("PHASE 4 VEC2TEXT SMOKE TEST")
    print("=" * 72)

    # --------------------------------------------------------
    # Load the exact canonical stored embeddings from Phase 1.
    # --------------------------------------------------------
    embeddings = np.load(DOC_EMBEDDINGS_PATH).astype(np.float32)
    doc_ids = np.load(DOC_IDS_PATH).astype(str)

    if embeddings.shape != (len(doc_ids), 768):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

    norms = np.linalg.norm(embeddings, axis=1)

    print(
        f"\nLoaded {len(doc_ids)} document embeddings "
        f"with shape {embeddings.shape}."
    )
    print(f"Embedding norm range: {norms.min():.6f} - {norms.max():.6f}")

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError(
            "Canonical embeddings are not approximately unit-normalized."
        )

    # --------------------------------------------------------
    # Load corpus text only for human-readable comparison.
    # --------------------------------------------------------
    corpus_path = find_corpus_path()
    corpus = load_corpus(corpus_path)
    print(f"Corpus: {corpus_path}")

    sample_indices = choose_sample_indices(
        doc_ids=doc_ids,
        corpus=corpus,
        num_samples=args.num_samples,
    )

    sample_embeddings = embeddings[sample_indices]

    # --------------------------------------------------------
    # Load the attacker and invert the clean embeddings.
    # --------------------------------------------------------
    device = choose_device(args.device)
    print(f"\nDevice: {device}")

    corrector = load_gtr_st_corrector(device)

    print(
        f"\nInverting {len(sample_indices)} clean embeddings "
        f"with num_steps={args.num_steps}..."
    )

    reconstructions = invert_numpy_embeddings(
        embeddings=sample_embeddings,
        corrector=corrector,
        device=device,
        num_steps=args.num_steps,
        sequence_beam_width=args.beam_width,
    )

    # --------------------------------------------------------
    # Print + save results.
    # --------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "vec2text_smoke.csv"

    rows = []

    for sample_number, (index, reconstruction) in enumerate(
        zip(sample_indices, reconstructions),
        start=1,
    ):
        doc_id = str(doc_ids[index])
        item = corpus[doc_id]

        title = str(item.get("title", "")).strip()
        body = str(item.get("text", "")).strip()
        reference = readable_reference(item)
        embedding_norm = float(norms[index])

        print("\n" + "-" * 72)
        print(f"Sample {sample_number}")
        print(f"Document ID: {doc_id}")
        print(f"Embedding norm: {embedding_norm:.6f}")
        print("\nREFERENCE (manual inspection only):")
        print(reference)
        print("\nVEC2TEXT RECONSTRUCTION:")
        print(reconstruction)

        rows.append(
            {
                "sample_number": sample_number,
                "doc_id": doc_id,
                "embedding_norm": embedding_norm,
                "title": title,
                "body_text": body,
                "reference_display": reference,
                "reconstruction": reconstruction,
                "device": str(device),
                "num_steps": args.num_steps,
                "beam_width": args.beam_width,
            }
        )

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 72)
    print("SMOKE TEST FINISHED")
    print("=" * 72)
    print(f"\nSaved:\n{output_path}")

    print(
        "\nSuccess criterion:"
        "\n- both checkpoints load,"
        "\n- cached 768-D unit-normalized embeddings are accepted,"
        "\n- Vec2Text returns non-empty reconstructions visibly related to the source."
    )


if __name__ == "__main__":
    main()
