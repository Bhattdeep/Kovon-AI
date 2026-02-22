"""
SQLAlchemy ORM models for Candidates and Jobs.
Metadata is stored in SQLite; embedding vectors live in ChromaDB.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, Integer, Float, DateTime, Text
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


def _now():
    return datetime.now(timezone.utc)


def _uuid():
    return str(uuid.uuid4())


class Candidate(Base):
    __tablename__ = "candidates"

    id: str = Column(String, primary_key=True, default=_uuid)
    name: str = Column(String(255), nullable=False)
    skill_description: str = Column(Text, nullable=False)
    experience: int = Column(Integer, nullable=False)  # years
    location: str = Column(String(255), nullable=False)
    created_at: datetime = Column(DateTime(timezone=True), default=_now)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "skill_description": self.skill_description,
            "experience": self.experience,
            "location": self.location,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Job(Base):
    __tablename__ = "jobs"

    id: str = Column(String, primary_key=True, default=_uuid)
    title: str = Column(String(255), nullable=False)
    country: str = Column(String(255), nullable=False)
    description: str = Column(Text, nullable=False)
    min_experience: int = Column(Integer, default=0)  # optional filter
    created_at: datetime = Column(DateTime(timezone=True), default=_now)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "country": self.country,
            "description": self.description,
            "min_experience": self.min_experience,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
