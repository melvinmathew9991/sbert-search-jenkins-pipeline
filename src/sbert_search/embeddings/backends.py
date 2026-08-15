"""Embedding backends.

Two fixes over the original ``src/embeddings.py``:

* The SentenceTransformer is loaded **once** per process. The original called
  ``SentenceTransformer('all-MiniLM-L6-v2')`` inside ``create_embeddings``, so
  every query re-loaded the model - hundreds of milliseconds at best, and a
  network round-trip on a cold cache.
* Vectors are L2-normalised by default, which is what makes an inner-product
  FAISS index compute cosine similarity. Without it, similarity is dominated by
  document length rather than relevance.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit length; all-zero rows are left untouched."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0.0, 1.0, norms)


class Embedder(Protocol):
    """Turns text into a ``(n, dim)`` float32 matrix."""

    name: str

    @property
    def dimension(self) -> int: ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SBertEmbedder:
    """Sentence-Transformers backend used in production."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
        normalize: bool = True,
    ) -> None:
        self.name = model_name
        self.batch_size = batch_size
        self.normalize = normalize

    @property
    def _model(self):
        return _load_sbert(self.name)

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Deterministic bag-of-words embedder with no model download.

    Not a semantic model - it exists so the *pipeline* (build, index, search,
    validate, deploy gate) can be exercised in unit tests and in CI without
    pulling a transformer. Never select it for production relevance.
    """

    def __init__(self, dimension: int = 64, normalize: bool = True) -> None:
        self.name = f"hashing-{dimension}"
        self._dimension = dimension
        self.normalize = normalize

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.split():
                # Python's hash() is salted per process; use a stable digest.
                bucket = _stable_hash(token) % self._dimension
                matrix[row, bucket] += 1.0
        return l2_normalize(matrix) if self.normalize else matrix


def _stable_hash(token: str) -> int:
    import hashlib

    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


@lru_cache(maxsize=2)
def _load_sbert(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "sentence-transformers is not installed. Install the ML extra: pip install -e '.[ml]'"
        ) from exc
    return SentenceTransformer(model_name)


def build_embedder(settings) -> Embedder:
    """Construct the embedder described by settings."""
    if settings.embedding_backend == "hashing":
        return HashingEmbedder(
            dimension=settings.hashing_dimension,
            normalize=settings.normalize_embeddings,
        )
    return SBertEmbedder(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        normalize=settings.normalize_embeddings,
    )
