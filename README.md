# 🚀 Kovon AI – Semantic Candidate–Job Matching Engine

A production-ready FastAPI backend that semantically matches blue & grey collar candidates to job postings using vector embeddings and cosine similarity search.

---

## Table of Contents
1. [Architecture](#architecture)
2. [Tech Stack](#tech-stack)
3. [Setup Instructions](#setup-instructions)
4. [API Endpoints](#api-endpoints)
5. [Embedding Model](#embedding-model)
6. [Similarity Metric](#similarity-metric)
7. [Matching Pipeline](#matching-pipeline)
8. [Test Scenarios](#test-scenarios)
9. [Bonus Features](#bonus-features)
10. [Docker Setup](#docker-setup)
11. [Project Structure](#project-structure)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI App                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  /candidates │  │    /jobs     │  │  /jobs/{id}/     │  │
│  │   (CRUD)     │  │    (CRUD)    │  │  match + explain │  │
│  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘  │
│         │                 │                    │            │
│  ┌──────▼─────────────────▼────────────────────▼─────────┐  │
│  │              Service Layer                             │  │
│  │  EmbeddingService  │  MatchingService  │  ExplainSvc  │  │
│  └──────┬─────────────────┬───────────────────┬──────────┘  │
│         │                 │                   │             │
│  ┌──────▼──────┐  ┌───────▼──────┐  ┌────────▼─────────┐  │
│  │  HuggingFace│  │   ChromaDB   │  │  SQLite (async)  │  │
│  │ all-MiniLM  │  │ (HNSW Index) │  │  (ORM metadata)  │  │
│  │  Embeddings │  │  Cosine Sim  │  │                  │  │
│  └─────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

**Data flow for candidate creation:**
```
POST /candidates
  → Validate (Pydantic)
  → Generate embedding (SentenceTransformer)
  → Save metadata (SQLite via SQLAlchemy async)
  → Store embedding (ChromaDB HNSW index)
  → Return 201
```

**Data flow for matching:**
```
GET /jobs/{id}/match
  → Fetch job embedding from ChromaDB
  → ANN cosine search over candidate collection
  → Join with SQLite for metadata
  → Apply filters (min_experience, country)
  → Re-rank (similarity DESC, experience DESC)
  → Return top-K
```

---

## Tech Stack

| Component | Technology | Reason |
|-----------|-----------|--------|
| Framework | FastAPI + Uvicorn | Async, fast, auto-docs |
| ORM | SQLAlchemy 2.0 async | Type-safe, async-native |
| Database | SQLite + aiosqlite | Zero setup, swap-able for Postgres |
| Vector DB | **ChromaDB** | Persistent, cosine HNSW, no server needed |
| Embeddings | **sentence-transformers/all-MiniLM-L6-v2** | Free, 384-dim, high accuracy |
| Validation | Pydantic v2 | Fast, strict, great error messages |
| Testing | pytest + pytest-asyncio | Async test support |

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- pip

### 1. Clone the repository
```bash
git clone https://github.com/your-username/kovon-matching-engine.git
cd kovon-matching-engine
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Linux/macOS
# or
venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
# Install PyTorch CPU-only first (lighter)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install all other dependencies
pip install -r requirements.txt
```

### 4. Configure environment
```bash
cp .env.example .env
# Edit .env if you want to use OpenAI embeddings (optional)
```

### 5. Start the server
```bash
uvicorn app.main:app --reload --port 8000
```

### 6. Open API docs
Visit: http://localhost:8000/docs

---

## API Endpoints

### Candidates

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/candidates` | Create candidate + generate embedding |
| `GET` | `/candidates` | List all candidates (paginated) |
| `GET` | `/candidates/{id}` | Get candidate by ID |
| `DELETE` | `/candidates/{id}` | Delete candidate |

**Create Candidate:**
```json
POST /candidates
{
  "name": "Rahul",
  "skill_description": "Registered nurse with 4 years ICU experience and German A2 level",
  "experience": 4,
  "location": "India"
}
```

### Jobs

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/jobs` | Create job + generate embedding |
| `GET` | `/jobs` | List all jobs (paginated) |
| `GET` | `/jobs/{id}` | Get job by ID |
| `DELETE` | `/jobs/{id}` | Delete job |
| `GET` | `/jobs/{id}/match` | **Match candidates to job** |
| `GET` | `/jobs/{id}/explain/{candidate_id}` | **Explain a match (bonus)** |

**Create Job:**
```json
POST /jobs
{
  "title": "ICU Nurse",
  "country": "Germany",
  "description": "Need ICU nurse with hospital experience and basic German",
  "min_experience": 2
}
```

**Match Response:**
```json
{
  "job_id": "uuid",
  "job_title": "ICU Nurse",
  "matches": [
    {
      "candidateId": "uuid",
      "name": "Rahul",
      "similarityScore": 0.87,
      "experience": 4,
      "location": "India",
      "skill_description": "..."
    }
  ]
}
```

**Match Query Parameters:**
| Param | Default | Description |
|-------|---------|-------------|
| `top_k` | 5 | Number of candidates to return |
| `min_experience` | from job | Override minimum experience filter |
| `country` | none | Filter candidates by location (substring) |

---

## Embedding Model

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

- **Dimensions:** 384
- **Training data:** 1 billion+ sentence pairs (SNLI, MultiNLI, Wikipedia, etc.)
- **Optimized for:** Semantic similarity via cosine distance
- **Size:** ~22 MB
- **License:** Apache 2.0 (free for commercial use)

This model maps text to a dense 384-dimensional vector space such that semantically similar texts map to nearby points. It is one of the best-performing small embedding models on the SBERT Semantic Textual Similarity benchmarks.

The model is loaded once at startup and cached in memory for the lifetime of the process.

---

## Similarity Metric

### Cosine Similarity

Given two embedding vectors **A** and **B**:

```
cosine_similarity(A, B) = (A · B) / (|A| × |B|)
```

Since we **L2-normalise** all embeddings before storage (via `normalize_embeddings=True` in SentenceTransformer), both vectors have unit norm, so:

```
cosine_similarity(A, B) = A · B  (dot product)
```

This gives a value in **[0, 1]** for typical sentence embeddings.

### Why cosine similarity?

1. **Length-invariant:** Measures the angle between vectors, not magnitude. A short and long description of the same role will score high.
2. **Semantic:** Captures meaning, not keyword overlap. "ICU nurse" and "intensive care unit registered nurse" score high.
3. **Industry standard:** Used by all major embedding-based retrieval systems.

### ChromaDB internals

ChromaDB stores the HNSW index with `hnsw:space = cosine`. When querying, it returns a **cosine distance** (lower = more similar):

```
cosine_distance = 1 - cosine_similarity
```

We invert this in our vector store wrapper:
```python
similarity = max(0.0, 1.0 - distance)
```

### Interpretation thresholds

| Score | Label | Meaning |
|-------|-------|---------|
| > 0.75 | 🟢 Strong match | Highly overlapping skills/requirements |
| 0.40 – 0.75 | 🟡 Partial match | Some overlap, further screening needed |
| < 0.40 | 🔴 Weak match | Different domains |

---

## Matching Pipeline

```
Step 1: Retrieve job embedding from ChromaDB
          ChromaDB.get(job_id) → 384-dim vector

Step 2: ANN cosine similarity search
          ChromaDB.query(job_embedding, n=20) → [candidate_id, distance]

Step 3: Fetch candidate metadata from SQLite
          JOIN on candidate IDs

Step 4: Apply filters
          - min_experience (from job or query param)
          - country filter (substring match on location)

Step 5: Re-rank
          Sort by: similarity_score DESC, experience DESC

Step 6: Return top-K
```

---

## Test Scenarios

Run all tests:
```bash
pytest tests/ -v
```

| Case | Candidate | Job | Expected Score |
|------|-----------|-----|----------------|
| 1 – Obvious | ICU nurse, German A2 | ICU nurse Germany | **> 0.75** ✅ |
| 2 – Partial | General ward nurse | ICU nurse Germany | Moderate |
| 3 – Different | Electrician | ICU nurse | **< 0.40** ✅ |
| 4 – Tie-breaker | Same skill, diff experience | Any | Senior ranks higher |
| 5 – Filter | 1yr experience | min_experience=5 | Excluded from results |

---

## Bonus Features

### ✅ LLM Explanation Endpoint
```
GET /jobs/{job_id}/explain/{candidate_id}
```
Returns a natural language explanation of why the candidate matches the job.

- **Without OpenAI key:** Uses a rich template-based explanation (always available).
- **With OpenAI key:** Uses GPT-3.5-turbo for a recruiter-quality explanation.

### ✅ Filtering
- `min_experience` query param (overrides job-level setting)
- `country` query param (substring match on candidate location)

### ✅ Caching
- Embedding model is loaded once and cached via `@lru_cache`
- ChromaDB HNSW index is persisted to disk (`./chroma_data`)
- SQLite WAL mode enabled for better concurrent reads

---

## Docker Setup

### Build and run with Docker Compose
```bash
docker-compose up --build
```

### Build manually
```bash
docker build -t kovon-matching-engine .
docker run -p 8000:8000 kovon-matching-engine
```

The Docker image:
- Pre-downloads the embedding model at build time (works offline)
- Uses PyTorch CPU-only build (no GPU required, ~500 MB image)
- Persists ChromaDB and SQLite via Docker volumes

---

## Project Structure

```
kovon-matching-engine/
├── app/
│   ├── main.py                  # FastAPI app, lifespan, middleware
│   ├── config.py                # Pydantic settings (env-var driven)
│   ├── api/
│   │   ├── candidates.py        # Candidate CRUD endpoints
│   │   └── jobs.py              # Job CRUD + match + explain endpoints
│   ├── services/
│   │   ├── embedding_service.py # HuggingFace / OpenAI embeddings
│   │   ├── matching_service.py  # Full matching pipeline
│   │   └── explanation_service.py # Template + LLM explanations
│   ├── db/
│   │   ├── database.py          # Async SQLAlchemy engine + session
│   │   └── vector_store.py      # ChromaDB wrapper (add/query/delete)
│   ├── models/
│   │   └── orm_models.py        # SQLAlchemy ORM: Candidate, Job
│   └── schemas/
│       └── schemas.py           # Pydantic v2 request/response schemas
├── tests/
│   └── test_matching.py         # Integration tests (all 3 scenarios)
├── Dockerfile                   # Multi-stage Docker build
├── docker-compose.yml
├── requirements.txt
├── pytest.ini
├── .env.example
└── kovon_postman_collection.json
```

---

## Design Decisions

1. **ChromaDB over FAISS:** ChromaDB provides a simpler API, built-in persistence, and metadata storage alongside vectors. FAISS requires manual serialization and a separate metadata store.

2. **SQLite over PostgreSQL:** Zero setup for development. The async SQLAlchemy setup makes it trivial to swap the `DATABASE_URL` to PostgreSQL for production.

3. **HuggingFace over OpenAI embeddings (default):** Free, offline, deterministic, and highly accurate. OpenAI embeddings are supported as an opt-in via env vars.

4. **Async throughout:** All DB operations and HTTP handlers are async, making the service non-blocking and horizontally scalable.

5. **Manual vector search (no LangChain):** As required by the assignment, vector storage and cosine similarity search are implemented manually against ChromaDB's API.
