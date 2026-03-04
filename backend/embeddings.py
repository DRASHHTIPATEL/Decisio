"""
Embedding service: OpenAI or Ollama embeddings for CSV rows and user queries.
"""
import logging
from typing import List

import numpy as np
from openai import OpenAI

logger = logging.getLogger(__name__)

# Ollama's nomic-embed-text dimension (default when using Ollama)
OLLAMA_EMBED_DIMENSION = 768


class EmbeddingService:
    """Service for generating embeddings via OpenAI API or Ollama (OpenAI-compatible)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        dimension: int | None = None,
    ):
        if base_url:
            # Ollama or any OpenAI-compatible embedding endpoint
            self.client = OpenAI(api_key=api_key or "ollama", base_url=base_url)
            self.model = model or "nomic-embed-text"
            self.dimension = dimension or OLLAMA_EMBED_DIMENSION
            logger.info("Using embeddings: %s (base_url=%s, dim=%s)", self.model, base_url, self.dimension)
        else:
            self.client = OpenAI(api_key=api_key)
            self.model = model or "text-embedding-3-small"
            self.dimension = dimension or 1536

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts; returns (n, dimension) numpy array."""
        if not texts:
            logger.warning("embed_texts called with empty list")
            return np.array([]).reshape(0, self.dimension)

        # Batch in chunks of 100 to avoid rate limits
        batch_size = 100
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(input=batch, model=self.model)
            embeddings = [e.embedding for e in response.data]
            all_embeddings.extend(embeddings)
            logger.debug("Embedded batch %s-%s", i, min(i + batch_size, len(texts)))

        return np.array(all_embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query; returns (1, dimension) array."""
        return self.embed_texts([query])
