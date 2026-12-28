"""CPU-compatible local embeddings via FastEmbed with deterministic offline fallback."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


class LocalEmbeddingService:
    """Provides local CPU embeddings using FastEmbed (BAAI/bge-small-en-v1.5).

    If FastEmbed cannot load (e.g., offline environment without cached weights),
    falls back cleanly to a deterministic 384-dim hashed n-gram embedding so
    unit tests and offline local workflows continue to function.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", allow_fastembed: bool = True) -> None:
        self.model_name = model_name
        self.allow_fastembed = allow_fastembed
        self._model = None
        self._backend_name = "uninitialized"

    def _ensure_model(self) -> None:
        if self._backend_name != "uninitialized":
            return
        if not self.allow_fastembed:
            self._backend_name = "deterministic_hash"
            return
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
            self._backend_name = f"fastembed:{self.model_name}"
        except Exception as exc:
            logger.warning("FastEmbed unavailable (%s); using deterministic local hash embeddings.", exc)
            self._model = None
            self._backend_name = "deterministic_hash"

    @property
    def backend_name(self) -> str:
        self._ensure_model()
        return self._backend_name

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_model()
        if self._model is not None:
            try:
                vectors = list(self._model.embed(list(texts)))
                return [v.tolist() for v in vectors]
            except Exception as exc:
                logger.warning("FastEmbed inference failed (%s); falling back to hash embeddings.", exc)
        return [self._hash_embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    @staticmethod
    def _hash_embed(text: str, dim: int = 384) -> list[float]:
        vec = [0.0] * dim
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        if not tokens:
            return vec
        # Unigrams + bigrams
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    @staticmethod
    def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom == 0.0:
            return 0.0
        return float(np.dot(va, vb) / denom)
