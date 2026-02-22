"""
Embedding Service
=================
Generates dense vector embeddings from text using one of two backends:

  1. HuggingFace sentence-transformers (default, free, runs locally)
     Model: sentence-transformers/all-MiniLM-L6-v2
       - 384-dimensional vectors
       - Trained on 1B+ sentence pairs
       - Optimised for semantic similarity (cosine)
       - ~22 MB model file

  2. OpenAI text-embedding-3-small (optional, requires OPENAI_API_KEY)

Why cosine similarity?
  Cosine similarity measures the angle between two vectors, not their
  magnitude.  This makes it robust to differences in text length.
  score = (A · B) / (|A| × |B|)   ∈ [-1, 1]  (normalised → [0, 1])
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import List

import numpy as np

from app.config import settings


# ── Backend loader ────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_sentence_transformer():
    """Load the HuggingFace model once and cache it."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return model


def _hf_embed(texts: List[str]) -> List[List[float]]:
    """Generate embeddings using the local sentence-transformer model."""
    model = _load_sentence_transformer()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return embeddings.tolist()


async def _openai_embed(texts: List[str]) -> List[List[float]]:
    """Generate embeddings via OpenAI API (async)."""
    import openai
    client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    response = await client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return [item.embedding for item in response.data]


# ── Public API ────────────────────────────────────────────────────────────────

class EmbeddingService:
    """
    Stateless service that wraps embedding generation.

    All public methods are async so they integrate cleanly with FastAPI.
    The HuggingFace model runs synchronously in an executor thread to avoid
    blocking the event loop.
    """

    async def embed_text(self, text: str) -> List[float]:
        """Return a normalised embedding vector for a single text."""
        results = await self.embed_batch([text])
        return results[0]

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Return normalised embedding vectors for a list of texts."""
        if settings.USE_OPENAI_EMBEDDINGS:
            return await _openai_embed(texts)

        # Run CPU-bound HF inference in a thread pool executor
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(None, _hf_embed, texts)
        return embeddings

    @staticmethod
    def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        """
        Manual cosine similarity calculation (for explainability endpoint).

        Both vectors are already L2-normalised (norm=1), so:
            cosine_similarity = dot(A, B)
        This gives a value in [0, 1] for non-negative embeddings.
        """
        a = np.array(vec_a, dtype=np.float32)
        b = np.array(vec_b, dtype=np.float32)
        dot = float(np.dot(a, b))
        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return round(dot / (norm_a * norm_b), 6)


# Singleton
embedding_service = EmbeddingService()
