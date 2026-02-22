"""
Jobs API
========
POST /jobs                              – Create a job and generate embedding
GET  /jobs                              – List all jobs
GET  /jobs/{id}                         – Get a single job
DELETE /jobs/{id}                       – Delete a job
GET  /jobs/{id}/match                   – Match candidates to a job
GET  /jobs/{id}/explain/{candidate_id}  – Explain why a candidate matches (bonus)
"""

from __future__ import annotations

import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db.database import get_db
from app.db.vector_store import vector_store, VectorStore
from app.models.orm_models import Job, Candidate
from app.schemas.schemas import (
    JobCreate,
    JobResponse,
    MatchResponse,
    ExplainResponse,
)
from app.services.embedding_service import embedding_service
from app.services.matching_service import matching_service
from app.services.explanation_service import explanation_service

router = APIRouter()


@router.post(
    "",
    response_model=JobResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a job posting and generate embedding",
)
async def create_job(
    payload: JobCreate,
    db: AsyncSession = Depends(get_db),
):
    """
    Creates a job posting, generates a semantic embedding for its
    `description`, and stores it in ChromaDB.
    """
    job_id = str(uuid.uuid4())

    # Generate embedding
    embedding = await embedding_service.embed_text(payload.description)

    # Persist metadata in SQLite
    job = Job(
        id=job_id,
        title=payload.title,
        country=payload.country,
        description=payload.description,
        min_experience=payload.min_experience,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    # Store embedding in ChromaDB
    vector_store.upsert(
        collection=VectorStore.JOB_COLLECTION,
        doc_id=job_id,
        embedding=embedding,
        metadata={"title": job.title, "country": job.country},
    )

    return job


@router.get(
    "",
    response_model=List[JobResponse],
    summary="List all job postings",
)
async def list_jobs(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Job).offset(skip).limit(limit))
    return result.scalars().all()


@router.get(
    "/{job_id}",
    response_model=JobResponse,
    summary="Get a job posting by ID",
)
async def get_job(job_id: str, db: AsyncSession = Depends(get_db)):
    job = await db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.delete(
    "/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a job posting",
)
async def delete_job(job_id: str, db: AsyncSession = Depends(get_db)):
    job = await db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    await db.delete(job)
    await db.commit()
    vector_store.delete(VectorStore.JOB_COLLECTION, job_id)


# ── Match Endpoint ────────────────────────────────────────────────────────────

@router.get(
    "/{job_id}/match",
    response_model=MatchResponse,
    summary="Get top-K semantically matched candidates for a job",
)
async def match_candidates(
    job_id: str,
    top_k: int = Query(default=5, ge=1, le=50, description="Number of candidates to return"),
    min_experience: Optional[int] = Query(
        default=None,
        ge=0,
        description="Override minimum experience filter (years)",
    ),
    country: Optional[str] = Query(
        default=None,
        description="Filter candidates by location (case-insensitive substring match)",
    ),
    db: AsyncSession = Depends(get_db),
):
    """
    **Matching Pipeline:**

    1. Retrieve the job embedding from ChromaDB.
    2. Perform cosine-similarity ANN search over all candidate embeddings.
    3. Re-rank by: `similarity_score DESC`, `experience DESC` (tie-breaker).
    4. Apply optional filters (`min_experience`, `country`).
    5. Return top-K results.

    **Similarity score** is cosine similarity in [0, 1]:
    - > 0.75 → strong match
    - 0.4 – 0.75 → partial match
    - < 0.4 → weak match
    """
    job, matches = await matching_service.match_candidates_for_job(
        job_id=job_id,
        db=db,
        min_experience=min_experience,
        country_filter=country,
        top_k=top_k,
    )

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return MatchResponse(
        job_id=job_id,
        job_title=job.title,
        matches=matches,
    )


# ── Explain Endpoint (Bonus) ──────────────────────────────────────────────────

@router.get(
    "/{job_id}/explain/{candidate_id}",
    response_model=ExplainResponse,
    summary="[Bonus] Explain why a candidate matches a job",
)
async def explain_match(
    job_id: str,
    candidate_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Returns a natural language explanation of why the candidate matches
    (or doesn't match) the job.

    - If `OPENAI_API_KEY` is set, uses GPT for a richer explanation.
    - Otherwise, uses a detailed template-based explanation.
    """
    job = await db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    candidate = await db.get(Candidate, candidate_id)
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found")

    # Compute similarity on-the-fly
    job_col = vector_store._jobs  # noqa: SLF001
    cand_col = vector_store._candidates  # noqa: SLF001

    job_result = job_col.get(ids=[job_id], include=["embeddings"])
    cand_result = cand_col.get(ids=[candidate_id], include=["embeddings"])

    if not job_result["ids"] or not cand_result["ids"]:
        raise HTTPException(
            status_code=422,
            detail="Embedding not found for job or candidate. Re-create the record.",
        )

    similarity = embedding_service.cosine_similarity(
        job_result["embeddings"][0],
        cand_result["embeddings"][0],
    )

    explanation = await explanation_service.explain(candidate, job, similarity)

    return ExplainResponse(
        job_id=job_id,
        candidate_id=candidate_id,
        similarity_score=similarity,
        explanation=explanation,
    )
