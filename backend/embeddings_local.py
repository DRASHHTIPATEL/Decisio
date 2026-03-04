"""Embedding service: OpenAI embeddings for CSV rows and user queries (local copy)."""
import logging
from typing import List

import numpy as np
from openai import OpenAI

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating embeddings via OpenAI API."""

    def __init__(self, api_key: str | None = None):
        self.client = OpenAI(api_key=api_key)
        self.model = "text-embedding-3-small"
        self.dimension = 1536  # text-embedding-3-small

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
