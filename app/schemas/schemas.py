"""
Pydantic v2 schemas for request validation and response serialisation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field, field_validator


# ──────────────────────────────────────────────
# Candidate schemas
# ──────────────────────────────────────────────

class CandidateCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255, examples=["Rahul"])
    skill_description: str = Field(
        ...,
        min_length=10,
        examples=["Registered nurse with 4 years ICU experience and German A2 level"],
    )
    experience: int = Field(..., ge=0, le=60, examples=[4])
    location: str = Field(..., min_length=1, max_length=255, examples=["India"])

    @field_validator("skill_description")
    @classmethod
    def skill_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("skill_description must not be blank")
        return v.strip()


class CandidateResponse(BaseModel):
    id: str
    name: str
    skill_description: str
    experience: int
    location: str
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


# ──────────────────────────────────────────────
# Job schemas
# ──────────────────────────────────────────────

class JobCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=255, examples=["ICU Nurse"])
    country: str = Field(..., min_length=1, max_length=255, examples=["Germany"])
    description: str = Field(
        ...,
        min_length=10,
        examples=["Need ICU nurse with hospital experience and basic German"],
    )
    min_experience: int = Field(
        default=0,
        ge=0,
        le=60,
        description="Minimum years of experience required (optional filter)",
    )

    @field_validator("description")
    @classmethod
    def desc_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("description must not be blank")
        return v.strip()


class JobResponse(BaseModel):
    id: str
    title: str
    country: str
    description: str
    min_experience: int
    created_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


# ──────────────────────────────────────────────
# Match schemas
# ──────────────────────────────────────────────

class MatchResult(BaseModel):
    candidateId: str
    name: str
    similarityScore: float = Field(..., description="Cosine similarity [0, 1]")
    experience: int
    location: str
    skill_description: str


class MatchResponse(BaseModel):
    job_id: str
    job_title: str
    matches: List[MatchResult]


# ──────────────────────────────────────────────
# Explanation schema
# ──────────────────────────────────────────────

class ExplainResponse(BaseModel):
    job_id: str
    candidate_id: str
    similarity_score: float
    explanation: str
