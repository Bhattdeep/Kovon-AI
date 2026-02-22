"""
Candidates API
==============
POST /candidates       – Create a candidate and generate embedding
GET  /candidates       – List all candidates (with pagination)
GET  /candidates/{id}  – Get a single candidate
DELETE /candidates/{id} – Delete a candidate
"""

from __future__ import annotations

import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.db.database import get_db
from app.db.vector_store import vector_store, VectorStore
from app.models.orm_models import Candidate
from app.schemas.schemas import CandidateCreate, CandidateResponse
from app.services.embedding_service import embedding_service

router = APIRouter()


@router.post(
    "",
    response_model=CandidateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a candidate profile and generate embedding",
)
async def create_candidate(
    payload: CandidateCreate,
    db: AsyncSession = Depends(get_db),
):
    """
    Creates a candidate, generates a semantic embedding for their
    `skill_description`, and stores it in ChromaDB.
    """
    candidate_id = str(uuid.uuid4())

    # Generate embedding for skill description
    embedding = await embedding_service.embed_text(payload.skill_description)

    # Persist metadata in SQLite
    candidate = Candidate(
        id=candidate_id,
        name=payload.name,
        skill_description=payload.skill_description,
        experience=payload.experience,
        location=payload.location,
    )
    db.add(candidate)
    await db.commit()
    await db.refresh(candidate)

    # Store embedding in ChromaDB
    vector_store.upsert(
        collection=VectorStore.CANDIDATE_COLLECTION,
        doc_id=candidate_id,
        embedding=embedding,
        metadata={
            "name": candidate.name,
            "experience": candidate.experience,
            "location": candidate.location,
        },
    )

    return candidate


@router.get(
    "",
    response_model=List[CandidateResponse],
    summary="List all candidates",
)
async def list_candidates(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Candidate).offset(skip).limit(limit))
    return result.scalars().all()


@router.get(
    "/{candidate_id}",
    response_model=CandidateResponse,
    summary="Get a candidate by ID",
)
async def get_candidate(candidate_id: str, db: AsyncSession = Depends(get_db)):
    candidate = await db.get(Candidate, candidate_id)
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return candidate


@router.delete(
    "/{candidate_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a candidate",
)
async def delete_candidate(candidate_id: str, db: AsyncSession = Depends(get_db)):
    candidate = await db.get(Candidate, candidate_id)
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found")

    await db.delete(candidate)
    await db.commit()

    # Remove from vector store
    vector_store.delete(VectorStore.CANDIDATE_COLLECTION, candidate_id)
