"""
Phase 1A: Generate OFFICIAL GTR-base SentenceTransformer embeddings.

Important change from the previous version:
We now use the complete official SentenceTransformer pipeline:

    Transformer
        ↓
    Mean Pooling
        ↓
    Learned Dense Layer
        ↓
    Normalize

instead of manually using only:

    T5 Encoder
        ↓
    Mean Pooling
        ↓
    Normalize

This ensures our retrieval embeddings match the standard
sentence-transformers/gtr-t5-base implementation.

Outputs:
    cache/scifact_query_gtr_st.npy
    cache/scifact_doc_gtr_st.npy
    cache/scifact_query_ids.npy
    cache/scifact_doc_ids.npy
"""

from pathlib import Path

import numpy as np
import torch
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from sentence_transformers import SentenceTransformer


# ============================================================
# Configuration
# ============================================================

DATASET_NAME = "scifact"
MODEL_NAME = "sentence-transformers/gtr-t5-base"

DATA_DIR = Path("data")
CACHE_DIR = Path("cache")

BATCH_SIZE = 16
MAX_LENGTH = 512


# ============================================================
# Step 1: Load SciFact
# ============================================================

print("=" * 70)
print("STEP 1: Loading SciFact")
print("=" * 70)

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

print("Number of documents:", len(corpus))
print("Number of queries:", len(queries))
print("Number of qrels:", len(qrels))


# ============================================================
# Step 2: Inspect one example
# ============================================================

print("\n" + "=" * 70)
print("STEP 2: Inspecting SciFact")
print("=" * 70)

example_query_id = next(iter(queries))
example_doc_id = next(iter(corpus))

print("\nExample query:")
print("ID:", example_query_id)
print("Text:", queries[example_query_id])

print("\nExample document:")
print("ID:", example_doc_id)
print("Title:", corpus[example_doc_id].get("title", ""))
print(
    "Text:",
    corpus[example_doc_id].get("text", "")[:500],
)

print("\nRelevant docs:")
print(qrels[example_query_id])


# ============================================================
# Step 3: Choose device
# ============================================================

if torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print("\n" + "=" * 70)
print("STEP 3: Loading official GTR-base")
print("=" * 70)

print("Device:", DEVICE)


# ============================================================
# Step 4: Load COMPLETE SentenceTransformer model
# ============================================================

model = SentenceTransformer(
    MODEL_NAME,
    device=DEVICE,
)

# Explicitly use GTR's supported maximum input length.
model.max_seq_length = MAX_LENGTH

print("\nModel architecture:")
print(model)

print(
    "\nEmbedding dimension:",
    model.get_sentence_embedding_dimension(),
)


# ============================================================
# Step 5: Prepare query/document texts
# ============================================================

print("\n" + "=" * 70)
print("STEP 4: Preparing text inputs")
print("=" * 70)

query_ids = list(queries.keys())

query_texts = [
    queries[qid]
    for qid in query_ids
]


def build_document_text(doc):
    """
    Combine SciFact title and body.

    GTR receives one text string for each document.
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

print("Queries to encode:", len(query_texts))
print("Documents to encode:", len(doc_texts))

print("\nSample query:")
print(query_texts[0])

print("\nSample document:")
print(doc_texts[0][:500])


# ============================================================
# Step 6: Small sanity check BEFORE full encoding
# ============================================================

print("\n" + "=" * 70)
print("STEP 5: GTR sanity check")
print("=" * 70)

sample_embeddings = model.encode(
    query_texts[:5],
    batch_size=5,
    convert_to_numpy=True,
    show_progress_bar=False,

    # The model itself already contains a Normalize module.
    # Setting this True is harmless and guarantees unit vectors.
    normalize_embeddings=True,
)

print(
    "Sample shape:",
    sample_embeddings.shape,
)

sample_norms = np.linalg.norm(
    sample_embeddings,
    axis=1,
)

print(
    "Sample norms:",
    sample_norms,
)

assert sample_embeddings.shape == (5, 768)

assert np.allclose(
    sample_norms,
    1.0,
    atol=1e-5,
)

print("Sanity check passed.")


# ============================================================
# Step 7: Encode ALL queries
# ============================================================

print("\n" + "=" * 70)
print("STEP 6: Encoding all queries")
print("=" * 70)

query_embeddings = model.encode(
    query_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)


# ============================================================
# Step 8: Encode ALL documents
# ============================================================

print("\n" + "=" * 70)
print("STEP 7: Encoding all documents")
print("=" * 70)

doc_embeddings = model.encode(
    doc_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)


# ============================================================
# Step 9: Verify output
# ============================================================

print("\n" + "=" * 70)
print("STEP 8: Verifying embeddings")
print("=" * 70)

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


query_norms = np.linalg.norm(
    query_embeddings,
    axis=1,
)

doc_norms = np.linalg.norm(
    doc_embeddings,
    axis=1,
)


print("\nQuery norm range:")
print(
    query_norms.min(),
    "to",
    query_norms.max(),
)

print("\nDocument norm range:")
print(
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


# ============================================================
# Step 10: Save NEW canonical embeddings
# ============================================================

print("\n" + "=" * 70)
print("STEP 9: Saving canonical GTR embeddings")
print("=" * 70)

CACHE_DIR.mkdir(exist_ok=True)


# IMPORTANT:
# We use new filenames so these cannot be confused with
# the previous manual mean-pooling embeddings.

query_path = (
    CACHE_DIR
    / "scifact_query_gtr_st.npy"
)

doc_path = (
    CACHE_DIR
    / "scifact_doc_gtr_st.npy"
)

query_ids_path = (
    CACHE_DIR
    / "scifact_query_ids.npy"
)

doc_ids_path = (
    CACHE_DIR
    / "scifact_doc_ids.npy"
)


np.save(
    query_path,
    query_embeddings.astype(np.float32),
)

np.save(
    doc_path,
    doc_embeddings.astype(np.float32),
)

np.save(
    query_ids_path,
    np.array(query_ids),
)

np.save(
    doc_ids_path,
    np.array(doc_ids),
)


print("Saved:", query_path)
print("Saved:", doc_path)
print("Saved:", query_ids_path)
print("Saved:", doc_ids_path)


# ============================================================
# Finished
# ============================================================

print("\n" + "=" * 70)
print("PHASE 1A AUDIT COMPLETE")
print("=" * 70)

print(
    """
Canonical retrieval embeddings are now:

    cache/scifact_query_gtr_st.npy
    cache/scifact_doc_gtr_st.npy

These are generated using the complete official
SentenceTransformer GTR-base pipeline.

Next:

    python src/phase1_retrieval.py
"""
)