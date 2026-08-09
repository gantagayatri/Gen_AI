"""
STEP 3 — GOLD: CHUNKING & EMBEDDINGS
=====================================
PURPOSE
    Turn each governed Silver document into overlapping text chunks,
    then embed each chunk into a dense numeric vector. This is the
    analytics-ready layer that everything else (vector index, RAG,
    agent) is built directly on top of.

LIBRARIES USED
    scikit-learn (TfidfVectorizer, TruncatedSVD)
        -> produces dense embedding vectors with ZERO external model
           download, so this stage runs fully offline. TfidfVectorizer
           scores each word by how distinctive it is to a document;
           TruncatedSVD then compresses that high-dimensional sparse
           matrix into a small dense vector (dimensionality reduction),
           which is what a real embedding vector looks like.
    pandas
        -> Silver Spark output is small enough post-chunking to work with
           as a plain DataFrame for this stage.
    pickle
        -> persists the fitted vectorizer/SVD + resulting embedding
           matrix to disk so later steps (vector index) can load them
           without recomputing.

WHY CHUNK AT ALL?
    An LLM's context window and a similarity search both work better on
    focused, topically narrow pieces of text rather than a whole 500-word
    document. Chunking with OVERLAP (chunk_size=400, overlap=80 here)
    means a fact that would otherwise be split across a chunk boundary
    still appears in full in at least one chunk.

PRODUCTION SWAP-IN
    TfidfEmbeddingProvider here is a stand-in. A production embedding
    model (Databricks-hosted BGE, OpenAI, or a Hugging Face
    sentence-transformer) is a drop-in replacement behind the exact same
    EmbeddingProvider interface — see the HuggingFaceEmbeddingProvider
    stub at the bottom of this file.
"""

import os
import pickle
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.common.embedding_provider import TfidfEmbeddingProvider  # noqa: E402

SILVER_DOCS_IN = os.path.join(os.path.dirname(__file__), "..", "..", "data", "silver", "docs")
GOLD_OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "gold")

CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
EMBEDDING_DIM = 15  # kept small since our demo corpus is tiny

# NOTE: The EmbeddingProvider interface and TfidfEmbeddingProvider
# implementation live in src/common/embedding_provider.py — factored out
# into a shared module (rather than defined here) so that Step 4's
# pickle.load() can resolve the class by a stable import path when it
# reloads the fitted provider in a different script.


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Simple sliding-window chunker with overlap."""
    chunks = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_gold():
    silver_df = pd.read_parquet(SILVER_DOCS_IN)

    records = []
    for _, row in silver_df.iterrows():
        chunks = chunk_text(row["clean_text"])
        for i, chunk in enumerate(chunks):
            records.append({
                "chunk_id": f"{row['doc_id']}_{i}",
                "doc_id": row["doc_id"],
                "source_file": os.path.basename(row["_source_file"]),
                "sensitivity_tag": row["sensitivity_tag"],
                "chunk_text": chunk,
            })
    chunk_df = pd.DataFrame(records)
    print(f"[GOLD] Generated {len(chunk_df)} chunks from {len(silver_df)} documents.")

    provider = TfidfEmbeddingProvider()
    provider.fit(chunk_df["chunk_text"].tolist())
    embeddings = provider.embed(chunk_df["chunk_text"].tolist())

    os.makedirs(GOLD_OUT_DIR, exist_ok=True)
    chunk_df.to_parquet(os.path.join(GOLD_OUT_DIR, "chunks.parquet"))
    with open(os.path.join(GOLD_OUT_DIR, "embeddings.pkl"), "wb") as f:
        pickle.dump({"embeddings": embeddings, "provider": provider}, f)

    print(f"[GOLD] Wrote chunk table + embedding matrix {embeddings.shape} -> {GOLD_OUT_DIR}")
    return chunk_df, embeddings


if __name__ == "__main__":
    chunk_df, embeddings = build_gold()
    print("\n--- Sample chunks ---")
    print(chunk_df[["chunk_id", "source_file", "sensitivity_tag"]].head(6).to_string(index=False))

# See src/common/embedding_provider.py for the HuggingFaceEmbeddingProvider
# production swap-in reference implementation.
