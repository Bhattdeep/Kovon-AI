"""
Explanation Service (Bonus)
===========================
Generates a natural language explanation of why a candidate matches a job.

Two strategies:
  1. Template-based (always available, no API key required)
  2. LLM-based via OpenAI ChatCompletion (if OPENAI_API_KEY is set)

The template strategy is used as a fallback so the endpoint always works.
"""

from __future__ import annotations

from app.config import settings
from app.models.orm_models import Candidate, Job


def _template_explanation(candidate: Candidate, job: Job, similarity: float) -> str:
    """Generate a structured explanation without an LLM."""
    score_label = (
        "excellent" if similarity >= 0.75
        else "moderate" if similarity >= 0.40
        else "low"
    )

    lines = [
        f"**Match Analysis: {candidate.name} → {job.title} ({job.country})**",
        "",
        f"Semantic similarity score: **{similarity:.2%}** ({score_label} match)",
        "",
        "**Candidate profile:**",
        f"- Skills: {candidate.skill_description}",
        f"- Experience: {candidate.experience} year(s)",
        f"- Location: {candidate.location}",
        "",
        "**Job requirements:**",
        f"- Role: {job.title} in {job.country}",
        f"- Description: {job.description}",
    ]

    if similarity >= 0.75:
        lines += [
            "",
            "**Why this is a strong match:**",
            "The candidate's skills and experience closely align with the job requirements. "
            "Key overlapping concepts detected by the semantic model suggest the candidate is "
            "well-positioned for this role.",
        ]
    elif similarity >= 0.40:
        lines += [
            "",
            "**Why this is a partial match:**",
            "The candidate shares some relevant skills with the job requirements but may lack "
            "certain specialisations or qualifications. Further screening is recommended.",
        ]
    else:
        lines += [
            "",
            "**Why this is a weak match:**",
            "The candidate's skill profile is significantly different from the job requirements. "
            "This candidate is unlikely to be suitable for this role without additional training.",
        ]

    return "\n".join(lines)


async def _llm_explanation(candidate: Candidate, job: Job, similarity: float) -> str:
    """Generate an explanation using OpenAI ChatCompletion."""
    import openai
    client = openai.AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    prompt = (
        f"You are an expert recruiter. Explain in 3-4 sentences why the following candidate "
        f"is a {similarity:.0%} semantic match for the job. Be specific about matching and "
        f"missing skills.\n\n"
        f"Candidate: {candidate.name}\n"
        f"Skills: {candidate.skill_description}\n"
        f"Experience: {candidate.experience} years\n"
        f"Location: {candidate.location}\n\n"
        f"Job Title: {job.title}\n"
        f"Country: {job.country}\n"
        f"Description: {job.description}\n"
    )

    response = await client.chat.completions.create(
        model=settings.EXPLANATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=250,
        temperature=0.4,
    )
    return response.choices[0].message.content.strip()


class ExplanationService:

    async def explain(self, candidate: Candidate, job: Job, similarity: float) -> str:
        """Return a natural language explanation (LLM if configured, else template)."""
        if settings.OPENAI_API_KEY and settings.USE_OPENAI_EMBEDDINGS:
            try:
                return await _llm_explanation(candidate, job, similarity)
            except Exception as exc:
                # Gracefully fall back to template
                print(f"OpenAI explanation failed ({exc}); using template fallback.")

        return _template_explanation(candidate, job, similarity)


explanation_service = ExplanationService()
