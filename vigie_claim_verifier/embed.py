"""Text embeddings for claim matching. Local and multilingual by default."""

import os
from typing import Protocol

import numpy as np

from .errors import VerifierError

DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-base"


class Embedder(Protocol):
    name: str

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """sentence-transformers, loaded on first use. Vectors are L2-normalised.

    E5 models expect "query: " and "passage: " prefixes; other models get the text as is.
    """

    def __init__(self, name: str = DEFAULT_EMBED_MODEL):
        self.name = name
        self._model = None
        self._e5 = "e5" in name.lower()

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise VerifierError(
                    "embed_not_installed",
                    'Embeddings need the embed extra: pip install "vigie-claim-verifier[embed]".',
                ) from exc
            self._model = SentenceTransformer(self.name)
        if self._e5:
            texts = [prefix + t for t in texts]
        vectors = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vectors, dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "query: ")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "passage: ")


def embedder_from_env() -> Embedder | None:
    """The configured embedder, or None when sentence-transformers is not installed."""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return None
    return SentenceTransformerEmbedder(os.environ.get("VERIFIER_EMBED_MODEL", "").strip()
                                       or DEFAULT_EMBED_MODEL)
