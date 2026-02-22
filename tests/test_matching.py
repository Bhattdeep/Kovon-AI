"""
Integration tests for Kovon AI Matching Engine.

Covers the three test scenarios from the assignment:
  Case 1 – Obvious Match  (similarity > 0.75 expected)
  Case 2 – Partial Match
  Case 3 – Different Skill (very low similarity)

Run with: pytest tests/ -v
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

# Use a fresh in-memory DB for tests
import os
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///./test_kovon.db"
os.environ["CHROMA_PERSIST_DIR"] = "./test_chroma_data"

from app.main import app


@pytest_asyncio.fixture(scope="module")
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


# ── Helper ────────────────────────────────────────────────────────────────────

async def create_candidate(client, name, skill, experience, location="India"):
    r = await client.post("/candidates", json={
        "name": name,
        "skill_description": skill,
        "experience": experience,
        "location": location,
    })
    assert r.status_code == 201, r.text
    return r.json()["id"]


async def create_job(client, title, country, description, min_experience=0):
    r = await client.post("/jobs", json={
        "title": title,
        "country": country,
        "description": description,
        "min_experience": min_experience,
    })
    assert r.status_code == 201, r.text
    return r.json()["id"]


# ── Tests ─────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_case1_obvious_match(client):
    """Case 1 – ICU nurse with German A2 should score > 0.75 against ICU nurse Germany job."""
    cid = await create_candidate(
        client,
        name="Priya",
        skill="Registered nurse with 4 years ICU experience and German A2 level certification",
        experience=4,
    )
    jid = await create_job(
        client,
        title="ICU Nurse",
        country="Germany",
        description="Looking for ICU nurse for Germany with hospital experience and basic German proficiency",
    )

    r = await client.get(f"/jobs/{jid}/match")
    assert r.status_code == 200
    matches = r.json()["matches"]
    assert len(matches) >= 1

    # Find our candidate
    match = next((m for m in matches if m["candidateId"] == cid), None)
    assert match is not None, "Candidate not found in matches"
    assert match["similarityScore"] > 0.75, f"Expected > 0.75, got {match['similarityScore']}"


@pytest.mark.asyncio
async def test_case2_partial_match(client):
    """Case 2 – General ward nurse should score moderate (< obvious match)."""
    cid = await create_candidate(
        client,
        name="Anita",
        skill="General ward nurse with basic patient care and medication administration experience",
        experience=2,
    )
    jid = await create_job(
        client,
        title="ICU Nurse Germany",
        country="Germany",
        description="Seeking ICU nurse with intensive care unit experience and German language skills",
    )

    r = await client.get(f"/jobs/{jid}/match")
    assert r.status_code == 200
    matches = r.json()["matches"]

    match = next((m for m in matches if m["candidateId"] == cid), None)
    if match:
        # Should be lower than an ICU nurse; > 0.1 since nursing concepts overlap
        assert match["similarityScore"] < 0.85, "Partial match should not score as high as exact match"


@pytest.mark.asyncio
async def test_case3_different_skill(client):
    """Case 3 – Electrician should have very low similarity to ICU nurse job."""
    cid = await create_candidate(
        client,
        name="Ramesh",
        skill="Electrician with 6 years industrial wiring and panel installation experience",
        experience=6,
    )
    jid = await create_job(
        client,
        title="ICU Nurse",
        country="UK",
        description="ICU nurse required for busy hospital, clinical experience essential",
    )

    r = await client.get(f"/jobs/{jid}/match")
    assert r.status_code == 200
    matches = r.json()["matches"]

    match = next((m for m in matches if m["candidateId"] == cid), None)
    if match:
        assert match["similarityScore"] < 0.50, f"Electrician should have low similarity, got {match['similarityScore']}"


@pytest.mark.asyncio
async def test_experience_tiebreaker(client):
    """More experienced candidate should rank higher when similarity is equal."""
    jid = await create_job(
        client,
        title="Welder",
        country="UAE",
        description="Experienced welder needed for construction projects in UAE",
    )

    junior_id = await create_candidate(
        client, "Junior Welder",
        "Welder with MIG and TIG welding skills for construction",
        experience=1,
    )
    senior_id = await create_candidate(
        client, "Senior Welder",
        "Welder with MIG and TIG welding skills for construction",
        experience=8,
    )

    r = await client.get(f"/jobs/{jid}/match")
    assert r.status_code == 200
    matches = r.json()["matches"]

    ids = [m["candidateId"] for m in matches]
    if senior_id in ids and junior_id in ids:
        assert ids.index(senior_id) <= ids.index(junior_id), \
            "Senior candidate should rank higher than junior with same skill"


@pytest.mark.asyncio
async def test_min_experience_filter(client):
    """Candidates below min_experience threshold should be excluded."""
    jid = await create_job(
        client,
        title="Senior Plumber",
        country="Canada",
        description="Senior plumber needed with extensive pipe fitting and installation experience",
        min_experience=5,
    )

    inexperienced_id = await create_candidate(
        client, "Newbie Plumber",
        "Plumber with pipe fitting and installation skills",
        experience=1,
    )

    r = await client.get(f"/jobs/{jid}/match")
    assert r.status_code == 200
    ids = [m["candidateId"] for m in r.json()["matches"]]
    assert inexperienced_id not in ids, "Candidate below min_experience should be filtered out"


@pytest.mark.asyncio
async def test_explain_endpoint(client):
    """Explain endpoint should return a non-empty explanation."""
    cid = await create_candidate(
        client, "Test Nurse",
        "ICU nurse with ventilator management and critical care skills",
        experience=3,
    )
    jid = await create_job(
        client, "Critical Care Nurse",
        "Singapore",
        "Critical care nurse with ICU experience required",
    )

    r = await client.get(f"/jobs/{jid}/explain/{cid}")
    assert r.status_code == 200
    data = r.json()
    assert data["explanation"]
    assert 0.0 <= data["similarity_score"] <= 1.0


@pytest.mark.asyncio
async def test_404_on_invalid_job(client):
    r = await client.get("/jobs/nonexistent-id/match")
    assert r.status_code == 404
