"""
Phase 1 (first half): Prepare SciFact embeddings.

This script:
1. Downloads and loads the SciFact dataset from BEIR.
2. Loads the GTR-base encoder.
3. Builds query and document text inputs.
4. Generates raw GTR embeddings.
5. Generates L2-normalized embeddings for retrieval.
6. Verifies embedding dimensions and norms.
7. Saves embeddings and IDs to cache/.

Later:
- Raw embeddings can be useful for Vec2Text compatibility.
- Normalized embeddings will be used for cosine retrieval,
  margin/density analysis, Gaussian noise experiments, and DP analysis.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from transformers import AutoTokenizer, T5EncoderModel


# ============================================================
# Configuration
# ============================================================

DATASET_NAME = "scifact"
MODEL_NAME = "sentence-transformers/gtr-t5-base"

DATA_DIR = Path("data")
CACHE_DIR = Path("cache")

# Start conservatively. We can increase this later if memory allows.
BATCH_SIZE = 16

# GTR-base supports sequences up to 512 tokens.
MAX_LENGTH = 512


# ============================================================
# Step 1: Load SciFact
# ============================================================

print("=" * 60)
print("STEP 1: Loading SciFact")
print("=" * 60)

DATA_DIR.mkdir(exist_ok=True)

dataset_url = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    f"thakur/BEIR/datasets/{DATASET_NAME}.zip"
)

# download_and_unzip will reuse the local dataset if it is
# already downloaded.
data_path = util.download_and_unzip(
    dataset_url,
    str(DATA_DIR),
)

corpus, queries, qrels = GenericDataLoader(
    data_folder=data_path
).load(split="test")

print(f"Number of documents: {len(corpus)}")
print(f"Number of queries:   {len(queries)}")
print(f"Number of qrels:     {len(qrels)}")


# ============================================================
# Step 2: Inspect one example
# ============================================================

print("\n" + "=" * 60)
print("STEP 2: Inspecting one SciFact example")
print("=" * 60)

example_query_id = next(iter(queries))
example_doc_id = next(iter(corpus))

print("\nExample query:")
print("ID:", example_query_id)
print("Text:", queries[example_query_id])

print("\nExample document:")
print("ID:", example_doc_id)
print(corpus[example_doc_id])

print("\nRelevant documents for example query:")
print(qrels[example_query_id])


# ============================================================
# Step 3: Select device
# ============================================================

# Use Apple MPS acceleration if available.
# Otherwise fall back to CPU.
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("\n" + "=" * 60)
print("STEP 3: Loading GTR-base")
print("=" * 60)

print("Device:", device)


# ============================================================
# Step 4: Load GTR-base tokenizer and encoder
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Use T5EncoderModel directly.
# GTR-base is an encoder model, so we do not need a T5 decoder.
model = T5EncoderModel.from_pretrained(MODEL_NAME)

model = model.to(device)
model.eval()

print("Embedding dimension:", model.config.d_model)


# ============================================================
# Step 5: Mean pooling
# ============================================================

def mean_pool(hidden_states, attention_mask):
    """
    Convert token-level hidden states into one embedding per text.

    hidden_states:
        Shape: [batch_size, sequence_length, hidden_dim]

    attention_mask:
        Shape: [batch_size, sequence_length]

    We only average real tokens and ignore padding tokens.
    """

    # Add a final dimension so the mask can be multiplied
    # with the hidden states.
    mask = attention_mask.unsqueeze(-1)

    # Sum embeddings of non-padding tokens.
    summed = (hidden_states * mask).sum(dim=1)

    # Count how many real tokens each sequence contains.
    counts = mask.sum(dim=1)

    # Mean pooling.
    return summed / counts


# ============================================================
# Step 6: Prepare query and document texts
# ============================================================

print("\n" + "=" * 60)
print("STEP 4: Preparing text inputs")
print("=" * 60)

# Keep the IDs in exactly the same order as their embeddings.
query_ids = list(queries.keys())
query_texts = [queries[qid] for qid in query_ids]


def build_document_text(doc):
    """
    Build one text string from a BEIR document.

    SciFact documents contain:
        {
            "title": "...",
            "text": "..."
        }

    We concatenate title and body so that both are represented
    in the document embedding.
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

print("Queries to encode:  ", len(query_texts))
print("Documents to encode:", len(doc_texts))

print("\nSample query text:")
print(query_texts[0])

print("\nSample document text (first 500 characters):")
print(doc_texts[0][:500])


# ============================================================
# Step 7: Encoding function
# ============================================================

def encode_texts(
    texts,
    batch_size=BATCH_SIZE,
    max_length=MAX_LENGTH,
):
    """
    Encode a list of texts using GTR-base.

    Returns:
        raw_embeddings:
            Raw mean-pooled GTR embeddings.

        normalized_embeddings:
            L2-normalized copies of the raw embeddings.

    Why save both?

    Raw:
        Useful later for maintaining compatibility with
        Vec2Text-style GTR embeddings.

    Normalized:
        Used for cosine retrieval and our Gaussian-noise
        / margin / density / DP experiments.
    """

    raw_batches = []
    normalized_batches = []

    total = len(texts)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)

        batch_texts = texts[start:end]

        # Tokenize this batch.
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

        # Move tensors to CPU/MPS.
        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        # No gradients are needed because we are only doing inference.
        with torch.inference_mode():
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )

            # Convert token-level representations into
            # one vector per query/document.
            raw_embeddings = mean_pool(
                outputs.last_hidden_state,
                inputs["attention_mask"],
            )

            # Make a normalized copy.
            normalized_embeddings = F.normalize(
                raw_embeddings,
                p=2,
                dim=1,
            )

        # Move results back to CPU before converting to NumPy.
        raw_batches.append(
            raw_embeddings.cpu().numpy()
        )

        normalized_batches.append(
            normalized_embeddings.cpu().numpy()
        )

        print(
            f"Encoded {end}/{total}",
            end="\r",
        )

    print()

    # Combine all batches into one matrix.
    raw_embeddings = np.concatenate(
        raw_batches,
        axis=0,
    )

    normalized_embeddings = np.concatenate(
        normalized_batches,
        axis=0,
    )

    return raw_embeddings, normalized_embeddings


# ============================================================
# Step 8: Encode all queries
# ============================================================

print("\n" + "=" * 60)
print("STEP 5: Encoding queries")
print("=" * 60)

query_raw, query_normalized = encode_texts(
    query_texts
)


# ============================================================
# Step 9: Encode all documents
# ============================================================

print("\n" + "=" * 60)
print("STEP 6: Encoding documents")
print("=" * 60)

doc_raw, doc_normalized = encode_texts(
    doc_texts
)


# ============================================================
# Step 10: Verify shapes
# ============================================================

print("\n" + "=" * 60)
print("STEP 7: Verifying embeddings")
print("=" * 60)

print("\nEmbedding shapes:")

print(
    "Query raw:       ",
    query_raw.shape,
)

print(
    "Query normalized:",
    query_normalized.shape,
)

print(
    "Document raw:       ",
    doc_raw.shape,
)

print(
    "Document normalized:",
    doc_normalized.shape,
)


# Expected:
#
# Query:
#     (300, 768)
#
# Documents:
#     (5183, 768)


# ============================================================
# Step 11: Verify L2 normalization
# ============================================================

query_norms = np.linalg.norm(
    query_normalized,
    axis=1,
)

doc_norms = np.linalg.norm(
    doc_normalized,
    axis=1,
)

print("\nNormalized query norms:")
print(
    "min   =",
    query_norms.min(),
)
print(
    "mean  =",
    query_norms.mean(),
)
print(
    "max   =",
    query_norms.max(),
)

print("\nNormalized document norms:")
print(
    "min   =",
    doc_norms.min(),
)
print(
    "mean  =",
    doc_norms.mean(),
)
print(
    "max   =",
    doc_norms.max(),
)


# We expect all of these values to be extremely close to 1.
assert np.allclose(
    query_norms,
    1.0,
    atol=1e-5,
), "Query embeddings are not properly normalized."

assert np.allclose(
    doc_norms,
    1.0,
    atol=1e-5,
), "Document embeddings are not properly normalized."


# ============================================================
# Step 12: Save embeddings to cache
# ============================================================

print("\n" + "=" * 60)
print("STEP 8: Saving cache")
print("=" * 60)

CACHE_DIR.mkdir(exist_ok=True)

# Raw embeddings
np.save(
    CACHE_DIR / "scifact_query_raw.npy",
    query_raw,
)

np.save(
    CACHE_DIR / "scifact_doc_raw.npy",
    doc_raw,
)

# Normalized embeddings
np.save(
    CACHE_DIR / "scifact_query_normalized.npy",
    query_normalized,
)

np.save(
    CACHE_DIR / "scifact_doc_normalized.npy",
    doc_normalized,
)

# IDs must be saved in exactly the same order as the embeddings.
np.save(
    CACHE_DIR / "scifact_query_ids.npy",
    np.array(query_ids),
)

np.save(
    CACHE_DIR / "scifact_doc_ids.npy",
    np.array(doc_ids),
)


# ============================================================
# Finished
# ============================================================

print("\nSaved files:")

for path in sorted(CACHE_DIR.glob("scifact_*.npy")):
    print(" -", path)

print("\n" + "=" * 60)
print("PHASE 1 FIRST HALF COMPLETE")
print("=" * 60)

print(
    """
Next step:
    Exact cosine retrieval using the normalized embeddings.

We will compute:

    similarity_matrix = query_embeddings @ doc_embeddings.T

Then, for every query, we will obtain:

    - Top-k retrieved document IDs
    - Relevant document ranks
    - Relevant similarity scores
    - Irrelevant competitor scores
    - Recall@1 / Recall@5 / Recall@10
    - MRR
    - NDCG@10
"""
)