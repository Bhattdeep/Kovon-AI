"""
Kovon AI – Semantic Candidate–Job Matching Engine
Main application entry point
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import candidates, jobs
from app.db.database import init_db
from app.db.vector_store import vector_store
from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup, clean up on shutdown."""
    # Initialize SQLite database
    await init_db()
    # Initialize ChromaDB vector store
    vector_store.initialize()
    print("✅ Database and vector store initialized.")
    yield
    print("🛑 Application shutting down.")


app = FastAPI(
    title="Kovon AI – Matching Engine",
    description=(
        "Semantic Candidate–Job Matching Engine for blue & grey collar talent. "
        "Uses sentence-transformer embeddings + ChromaDB vector search."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(candidates.router, prefix="/candidates", tags=["Candidates"])
app.include_router(jobs.router, prefix="/jobs", tags=["Jobs"])


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "Kovon AI Matching Engine",
        "status": "running",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok", "embedding_model": settings.EMBEDDING_MODEL}
