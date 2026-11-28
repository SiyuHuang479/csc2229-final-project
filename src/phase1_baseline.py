"""
Phase 1A: Generate clean GTR-base embeddings for SciFact.

Pipeline:
    SciFact text
        ↓
    sentence-transformers/gtr-t5-base
        ↓
    Transformer
        ↓
    Mean Pooling
        ↓
    Dense
        ↓
    L2 Normalize
        ↓
    Cached embeddings

Outputs:
    cache/scifact_query_gtr_st.npy
    cache/scifact_doc_gtr_st.npy
    cache/scifact_query_ids.npy
    cache/scifact_doc_ids.npy
"""

from pathlib import Path

import numpy as np
import torch
import argparse
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from sentence_transformers import SentenceTransformer


# ============================================================
# Configuration
# ============================================================

DEFAULT_DATASET_NAME = "scifact"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate GTR-base embeddings for a BEIR dataset."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help=f"BEIR dataset name (default: {DEFAULT_DATASET_NAME}).",
    )
    return parser.parse_args()


args = parse_args()
DATASET_NAME = args.dataset

MODEL_NAME = "sentence-transformers/gtr-t5-base"

DATA_DIR = Path("data")
CACHE_DIR = Path("cache")

BATCH_SIZE = 16
MAX_LENGTH = 512


# ============================================================
# Load SciFact
# ============================================================

print(f"Loading {DATASET_NAME}...")

DATA_DIR.mkdir(exist_ok=True)

dataset_url = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    f"thakur/BEIR/datasets/{DATASET_NAME}.zip"
)

data_path = util.download_and_unzip(
    dataset_url,
    str(DATA_DIR),
)

corpus, queries, qrels = GenericDataLoader(
    data_folder=data_path
).load(split="test")

print(f"Documents: {len(corpus)}")
print(f"Queries:   {len(queries)}")


# ============================================================
# Load GTR-base
# ============================================================

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"\nLoading {MODEL_NAME}")
print(f"Device: {device}")

model = SentenceTransformer(
    MODEL_NAME,
    device=device,
)

model.max_seq_length = MAX_LENGTH


# ============================================================
# Prepare text inputs
# ============================================================

query_ids = list(queries.keys())

query_texts = [
    queries[query_id]
    for query_id in query_ids
]


def build_document_text(doc):
    """
    Represent each SciFact document as:

        title + body text
    """

    title = doc.get("title", "").strip()
    text = doc.get("text", "").strip()

    if title:
        return f"{title} {text}"

    return text


doc_ids = list(corpus.keys())

doc_texts = [
    build_document_text(corpus[doc_id])
    for doc_id in doc_ids
]


# ============================================================
# Encode queries
# ============================================================

print("\nEncoding queries...")

query_embeddings = model.encode(
    query_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)


# ============================================================
# Encode documents
# ============================================================

print("\nEncoding documents...")

doc_embeddings = model.encode(
    doc_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)


# ============================================================
# Validate output
# ============================================================

assert query_embeddings.shape == (
    len(query_ids),
    768,
)

assert doc_embeddings.shape == (
    len(doc_ids),
    768,
)

assert np.allclose(
    np.linalg.norm(query_embeddings, axis=1),
    1.0,
    atol=1e-5,
)

assert np.allclose(
    np.linalg.norm(doc_embeddings, axis=1),
    1.0,
    atol=1e-5,
)


# ============================================================
# Save cache
# ============================================================

CACHE_DIR.mkdir(exist_ok=True)

np.save(
    CACHE_DIR / f"{DATASET_NAME}_query_gtr_st.npy",
    query_embeddings.astype(np.float32),
)

np.save(
    CACHE_DIR / f"{DATASET_NAME}_doc_gtr_st.npy",
    doc_embeddings.astype(np.float32),
)

np.save(
    CACHE_DIR / f"{DATASET_NAME}_query_ids.npy",
    np.array(query_ids),
)

np.save(
    CACHE_DIR / f"{DATASET_NAME}_doc_ids.npy",
    np.array(doc_ids),
)


print("\nSaved embeddings:")
print(
    CACHE_DIR / f"{DATASET_NAME}_query_gtr_st.npy"
)
print(
    CACHE_DIR / f"{DATASET_NAME}_doc_gtr_st.npy"
)

print("\nPhase 1A complete.")