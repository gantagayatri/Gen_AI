"""
Shared EmbeddingProvider interface + local implementation.
Factored into its own module (rather than living inside 03_gold) so that
pickle can locate the class by a stable import path when Step 4 loads the
saved embeddings.pkl file back in a different script.
"""

from abc import ABC, abstractmethod

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

EMBEDDING_DIM = 15


class EmbeddingProvider(ABC):
    @abstractmethod
    def fit(self, corpus: list[str]):
        ...

    @abstractmethod
    def embed(self, texts: list[str]):
        ...


class TfidfEmbeddingProvider(EmbeddingProvider):
    """Offline, dependency-free stand-in used in this demo."""

    def __init__(self, n_components=EMBEDDING_DIM):
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)

    def fit(self, corpus):
        tfidf_matrix = self.vectorizer.fit_transform(corpus)
        n_comp = min(self.svd.n_components, tfidf_matrix.shape[1] - 1, tfidf_matrix.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=max(n_comp, 2), random_state=42)
        self.svd.fit(tfidf_matrix)
        return self

    def embed(self, texts):
        tfidf_matrix = self.vectorizer.transform(texts)
        dense = self.svd.transform(tfidf_matrix)
        return normalize(dense)


# ---------------------------------------------------------------------------
# PRODUCTION SWAP-IN — real transformer embedding model
# (requires network + model weights; not run in this offline demo)
# ---------------------------------------------------------------------------
# class HuggingFaceEmbeddingProvider(EmbeddingProvider):
#     def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
#         from sentence_transformers import SentenceTransformer
#         self.model = SentenceTransformer(model_name)
#
#     def fit(self, corpus):
#         return self
#
#     def embed(self, texts):
#         return self.model.encode(texts, normalize_embeddings=True)
