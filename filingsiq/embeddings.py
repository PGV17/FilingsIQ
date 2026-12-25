"""Local BGE embeddings used only for annual-report retrieval."""

from __future__ import annotations

import logging
from typing import Protocol

from filingsiq.config import Settings

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedder:
    """Thin wrapper around fastembed's local ONNX BGE model."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            cache_dir = self.settings.data_dir / "fastembed_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Loading local embedding model %s (cache=%s)",
                self.settings.embedding_model,
                cache_dir,
            )
            self._model = TextEmbedding(
                model_name=self.settings.embedding_model,
                cache_dir=str(cache_dir),
            )
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        return [list(map(float, vector)) for vector in model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_texts([text])
        return vectors[0] if vectors else []
