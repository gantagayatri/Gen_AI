"""
STEP 4 — VECTOR INDEX (FAISS)
==============================
PURPOSE
    Build a searchable similarity index over the Gold-layer embeddings so
    that, given a new question, we can instantly find the most relevant
    chunks by vector similarity instead of scanning every document.

LIBRARIES USED
    faiss (Facebook AI Similarity Search)
        -> a C++/Python library purpose-built for fast nearest-neighbor
           search over dense vectors, even at billions-of-vectors scale.
           We use IndexFlatIP (Flat = exact search, IP = Inner Product).
    numpy
        -> vectors need to be float32 and contiguous in memory for FAISS.

HOW SIMILARITY SEARCH WORKS HERE
    Because our embeddings are L2-normalized (see Step 3), the inner
    product between two vectors is mathematically equivalent to their
    cosine similarity. So IndexFlatIP with normalized vectors gives us
    cosine similarity search, which is the standard choice for text
    embeddings since it captures directional (semantic) similarity
    rather than being skewed by document length.

    A "Flat" index compares the query against every vector directly —
    perfectly accurate, and fine at this small scale. Production systems
    with millions of vectors would use an approximate index (e.g. HNSW
    or IVF) to trade a small amount of accuracy for much faster search —
    Databricks Vector Search handles that trade-off automatically.

WHAT THIS REPLACES / IS REPLACED BY
    In production on Databricks, this entire file is replaced by a
    managed Databricks Vector Search Delta Sync Index (see
    src/07_databricks_production/vector_search_setup.py), which keeps
    itself in sync with the Gold Delta table automatically instead of
    needing an explicit rebuild step.
"""

import os
import pickle
import sys

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.common.embedding_provider import TfidfEmbeddingProvider  # noqa: F401,E402
# ^ imported (even though unused directly) so pickle.load() below can
#   resolve the TfidfEmbeddingProvider class saved into embeddings.pkl.

GOLD_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "gold")


class VectorIndex:
    def __init__(self):
        self.index = None
        self.chunk_df = None
        self.provider = None

    def build(self):
        self.chunk_df = pd.read_parquet(os.path.join(GOLD_DIR, "chunks.parquet"))
        with open(os.path.join(GOLD_DIR, "embeddings.pkl"), "rb") as f:
            gold = pickle.load(f)
        embeddings = np.asarray(gold["embeddings"], dtype="float32")
        self.provider = gold["provider"]

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # inner product == cosine sim on normalized vectors
        self.index.add(embeddings)
        print(f"[VECTOR INDEX] Built FAISS index with {self.index.ntotal} vectors (dim={dim}).")
        return self

    def search(self, query_text, top_k=3, allowed_tags=None):
        """Embed the query with the SAME fitted provider used at index-build
        time, then return the top_k most similar chunks — optionally
        filtered to only chunks whose sensitivity_tag is in allowed_tags.
        This tag filter is the retrieval-time governance control described
        in the Silver step: a chunk tagged confidential_hr simply never
        gets returned to a caller who isn't allowed to see it.
        """
        query_vec = self.provider.embed([query_text]).astype("float32")
        # Over-fetch, then filter by tag, since FAISS itself has no concept
        # of metadata filtering in this simple flat-index setup.
        scores, indices = self.index.search(query_vec, min(top_k * 3, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            row = self.chunk_df.iloc[idx]
            if allowed_tags is not None and row["sensitivity_tag"] not in allowed_tags:
                continue
            results.append({
                "score": float(score),
                "chunk_id": row["chunk_id"],
                "source_file": row["source_file"],
                "sensitivity_tag": row["sensitivity_tag"],
                "chunk_text": row["chunk_text"],
            })
            if len(results) >= top_k:
                break
        return results


if __name__ == "__main__":
    vi = VectorIndex().build()

    query = "how many days of annual leave do I get"
    print(f"\n[VECTOR INDEX] Query: {query!r}")
    for r in vi.search(query, top_k=3):
        preview = r["chunk_text"][:70].replace("\n", " ")
        print(f"{r['score']:.3f} | {r['source_file']} | {preview}...")

    print(f"\n[VECTOR INDEX] Same query, filtered to allowed_tags=['internal'] only "
          f"(should exclude the HR-confidential result):")
    for r in vi.search(query, top_k=3, allowed_tags=["internal"]):
        preview = r["chunk_text"][:70].replace("\n", " ")
        print(f"{r['score']:.3f} | {r['source_file']} | {preview}...")
