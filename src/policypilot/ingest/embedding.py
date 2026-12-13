"""Turning text into vectors, with an offline default.

Two backends behind one interface:

- `hashing` is deterministic, needs no download and is the default. It is a
  hashed bag-of-words projection: a real vector space in the sense that the
  same text always maps to the same point and shared vocabulary moves two texts
  closer, but it carries no semantics. It exists so the test suite, CI and a
  fresh clone all work without pulling two gigabytes of torch.
- `local` is the real thing, `BAAI/bge-small-en-v1.5` through
  sentence-transformers, installed with the `models` extra.

Being explicit about this matters for honesty: retrieval numbers measured on
the hashing backend are not a measure of embedding quality, and
`docs/results.md` has to say which backend produced them.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

from policypilot.config import settings

log = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9]+")

# bge asks for this prefix on the query side only; it is part of how the model
# was trained and omitting it measurably hurts retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dimensions: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """Unit length, so cosine distance is a dot product.

    pgvector's `vector_cosine_ops` does not require this, but normalising once
    at write time keeps the stored vectors comparable and makes a zero vector
    (a chunk with no known words) harmless rather than a division by zero.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEmbedder:
    """Deterministic, offline, no download. The default."""

    name = "hashing"

    def __init__(self, dimensions: int | None = None) -> None:
        self.dimensions = dimensions or settings.embedding_dimensions

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        words = _WORD.findall(text.lower())
        if not words:
            return vector

        for word in words:
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            # The sign comes from a different part of the digest, so that
            # unrelated words cancel instead of all pushing the same way.
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        return vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        return _normalise(np.vstack([self._vector(text) for text in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class LocalEmbedder:
    """`BAAI/bge-small-en-v1.5` through sentence-transformers."""

    name = "local"

    def __init__(self, model_name: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            model_name or settings.embedding_model,
            cache_folder=str(settings.resolve(settings.model_cache_dir)),
        )
        self.dimensions = int(self._model.get_sentence_embedding_dimension())
        if self.dimensions != settings.embedding_dimensions:
            raise ValueError(
                f"{settings.embedding_model} returns {self.dimensions} dimensions but the "
                f"schema stores vector({settings.embedding_dimensions}); a migration is needed"
            )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        return np.asarray(
            self._model.encode(
                texts,
                batch_size=settings.embedding_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([BGE_QUERY_PREFIX + text])[0]


def build_embedder(backend: str | None = None) -> Embedder:
    """The embedder named by configuration."""
    choice = (backend or settings.embedding_backend).lower()

    if choice == "hashing":
        return HashingEmbedder()

    if choice == "local":
        try:
            return LocalEmbedder()
        except ImportError as exc:
            raise ImportError(
                "EMBEDDING_BACKEND=local needs sentence-transformers. "
                "Install it with `make models`, or use EMBEDDING_BACKEND=hashing."
            ) from exc

    raise ValueError(f"unknown embedding backend {choice!r}; use 'hashing' or 'local'")
