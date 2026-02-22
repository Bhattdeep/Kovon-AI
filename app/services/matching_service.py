"""
Matching Service
================
Orchestrates the full candidate–job semantic matching pipeline:

  Step 1  – Retrieve the job's embedding from ChromaDB.
  Step 2  – Perform approximate nearest-neighbour (ANN) search over the
             candidate collection using cosine distance.
  Step 3  – Re-rank results:
               primary   → similarity score (descending)
               secondary → experience (descending, tie-breaker)
  Step 4  – Optionally filter by minimum experience and country.
  Step 5  – Return top-K enriched results (joined with SQLite metadata).

Similarity Metric Explained
----------------------------
ChromaDB stores L2-normalised vectors and uses cosine *distance* for its
HNSW index.

    cosine_distance = 1 - cosine_similarity

We convert back:
    similarity = 1 - distance   ∈ [0, 1]

A similarity of 1.0 means the two texts are semantically identical;
0.0 means completely orthogonal (unrelated).

Threshold heuristics (from test scenarios):
  > 0.75  → strong match  (e.g. ICU nurse ↔ ICU nurse Germany)
  0.4–0.75 → partial match (e.g. general ward nurse ↔ ICU nurse)
  < 0.4   → weak/no match  (e.g. electrician ↔ ICU nurse)
"""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db.vector_store import vector_store, VectorStore
from app.models.orm_models import Candidate, Job
from app.schemas.schemas import MatchResult
from app.config import settings


class MatchingService:

    async def match_candidates_for_job(
        self,
        job_id: str,
        db: AsyncSession,
        min_experience: Optional[int] = None,
        country_filter: Optional[str] = None,
        top_k: int | None = None,
    ) -> tuple[Job | None, List[MatchResult]]:
        """
        Main matching pipeline.

        Returns (job, ranked_matches) or (None, []) if job not found.
        """
        if top_k is None:
            top_k = settings.TOP_K_CANDIDATES

        # ── Fetch job from DB ──────────────────────────────────────────────
        job = await db.get(Job, job_id)
        if job is None:
            return None, []

        # ── Retrieve job embedding from ChromaDB ───────────────────────────
        job_col = vector_store._jobs  # noqa: SLF001
        job_result = job_col.get(ids=[job_id], include=["embeddings"])
        if not job_result["ids"]:
            return job, []  # job exists in DB but embedding missing

        job_embedding = job_result["embeddings"][0]

        # ── Vector search over candidate collection ────────────────────────
        # Fetch more than top_k so we have room to filter & re-rank
        fetch_n = min(max(top_k * 4, 20), vector_store.collection_count(VectorStore.CANDIDATE_COLLECTION) or 1)
        raw_matches = vector_store.query(
            collection=VectorStore.CANDIDATE_COLLECTION,
            query_embedding=job_embedding,
            n_results=fetch_n,
        )

        if not raw_matches:
            return job, []

        # ── Enrich with candidate metadata from SQLite ─────────────────────
        candidate_ids = [m["id"] for m in raw_matches]
        stmt = select(Candidate).where(Candidate.id.in_(candidate_ids))
        result = await db.execute(stmt)
        candidates_map: dict[str, Candidate] = {c.id: c for c in result.scalars().all()}

        sim_map = {m["id"]: m["similarity"] for m in raw_matches}

        # ── Build result list with optional filters ────────────────────────
        matches: List[MatchResult] = []
        for cid, candidate in candidates_map.items():
            # Filter: minimum experience
            eff_min_exp = min_experience if min_experience is not None else job.min_experience
            if eff_min_exp and candidate.experience < eff_min_exp:
                continue

            # Filter: country (loose case-insensitive substring match)
            if country_filter and country_filter.lower() not in candidate.location.lower():
                continue

            matches.append(
                MatchResult(
                    candidateId=cid,
                    name=candidate.name,
                    similarityScore=sim_map.get(cid, 0.0),
                    experience=candidate.experience,
                    location=candidate.location,
                    skill_description=candidate.skill_description,
                )
            )

        # ── Re-rank: similarity DESC, then experience DESC ─────────────────
        matches.sort(key=lambda m: (m.similarityScore, m.experience), reverse=True)

        return job, matches[:top_k]


matching_service = MatchingService()
