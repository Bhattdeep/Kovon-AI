"""
ChromaDB vector store wrapper.

Two collections are maintained:
  - "candidates"  → embeddings for candidate skill descriptions
  - "jobs"        → embeddings for job descriptions

Cosine similarity is used (ChromaDB default for dot-product space; we store
L2-normalised vectors so dot-product == cosine similarity).
"""

from __future__ import annotations

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings


class VectorStore:
    """Thin wrapper around ChromaDB providing add / query / delete operations."""

    CANDIDATE_COLLECTION = "candidates"
    JOB_COLLECTION = "jobs"

    def __init__(self):
        self._client: chromadb.ClientAPI | None = None
        self._candidates = None
        self._jobs = None

    def initialize(self):
        """Create (or open) a persistent ChromaDB client and collections."""
        self._client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # cosine distance ⟺ cosine similarity when we query with include=['distances']
        self._candidates = self._client.get_or_create_collection(
            name=self.CANDIDATE_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._jobs = self._client.get_or_create_collection(
            name=self.JOB_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Internal helpers ──────────────────────────────────────────────────

    def _col(self, collection: str):
        if collection == self.CANDIDATE_COLLECTION:
            return self._candidates
        return self._jobs

    # ── Public API ────────────────────────────────────────────────────────

    def upsert(self, collection: str, doc_id: str, embedding: list[float], metadata: dict):
        """Add or update a single document embedding."""
        self._col(collection).upsert(
            ids=[doc_id],
            embeddings=[embedding],
            metadatas=[metadata],
        )

    def query(
        self,
        collection: str,
        query_embedding: list[float],
        n_results: int = 10,
    ) -> list[dict]:
        """
        Return the top-n most similar documents.

        ChromaDB returns *distance* (lower = more similar) when using cosine space.
        We convert: similarity = 1 - distance  →  range [0, 1].

        Returns a list of dicts: {"id": str, "similarity": float, "metadata": dict}
        """
        col = self._col(collection)
        count = col.count()
        if count == 0:
            return []

        n_results = min(n_results, count)

        results = col.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["distances", "metadatas"],
        )

        output = []
        for doc_id, distance, metadata in zip(
            results["ids"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # cosine distance ∈ [0, 2]; typical range [0, 1] after normalisation
            similarity = max(0.0, 1.0 - distance)
            output.append({"id": doc_id, "similarity": round(similarity, 6), "metadata": metadata})

        return output

    def delete(self, collection: str, doc_id: str):
        """Remove an embedding from the collection."""
        try:
            self._col(collection).delete(ids=[doc_id])
        except Exception:
            pass  # ignore if not found

    def collection_count(self, collection: str) -> int:
        return self._col(collection).count()


# Singleton instance – imported by services
vector_store = VectorStore()
