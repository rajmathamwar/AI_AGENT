from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List


FALLBACK_REASON = "Fallback gap analysis generated from role/resume keyword comparison."
SKILL_ALIAS = {
    "fastapi": "FastAPI",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "docker": "Docker",
    "aws": "AWS",
    "kubernetes": "Kubernetes",
    "api": "API",
    "rest": "REST",
    "ci/cd": "CI/CD",
    "git": "Git",
    "engineer": "Engineer",
    "intern": "Intern",
    "developer": "Developer",
}


@dataclass(frozen=True)
class AgentOutputs:
    """Structured outputs produced by the interview & skill-gap agent."""

    interview_questions: List[str]
    skill_gaps: List[str]
    suggested_learning_topics: List[str]
    mock_interview_answers: List[Dict[str, str]]  # [{question, answer}]
    reasoning: str
    fallback_used: bool
    matched_skills: List[str]
    missing_skills: List[str]
    skill_match_score: float


def _safe_json_loads(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def _find_concatenated_parts(token: str) -> List[str]:
    low = token.lower()
    parts: List[str] = []

    i = 0
    sorted_keys = sorted(SKILL_ALIAS.keys(), key=len, reverse=True)
    while i < len(low):
        matched = False
        for key in sorted_keys:
            if low.startswith(key, i):
                parts.append(key)
                i += len(key)
                matched = True
                break
        if not matched:
            i += 1

    if len(parts) > 1:
        return parts

    # Try CamelCase boundary split as fallback
    camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", token)
    if len(camel_parts) > 1:
        return [part.lower() for part in camel_parts]

    return []


def _normalize_skill(token: str) -> str:
    normalized = token.strip().lower()
    mapped = SKILL_ALIAS.get(normalized)
    if mapped:
        return mapped
    if normalized.endswith("s") and normalized[:-1] in SKILL_ALIAS:
        return SKILL_ALIAS[normalized[:-1]]

    parts = _find_concatenated_parts(token)
    if parts:
        normalized_parts = [_normalize_skill(part) for part in parts]
        return ", ".join([p for p in normalized_parts if p])

    return token.strip().title()


def _extract_skill_matches(job_role: str, resume_text: str) -> Dict[str, Any]:
    raw_required = re.findall(r"[A-Za-z0-9\+\-#_]+", job_role)
    raw_have = re.findall(r"[A-Za-z0-9\+\-#_]+", resume_text)

    required_tokens: List[str] = []
    have_tokens: List[str] = []

    for token in raw_required:
        parts = _find_concatenated_parts(token)
        required_tokens.extend(parts or [token])

    for token in raw_have:
        parts = _find_concatenated_parts(token)
        have_tokens.extend(parts or [token])

    required_skills = {_normalize_skill(s) for s in required_tokens if s}
    have_skills = {_normalize_skill(s) for s in have_tokens if s}

    matched = [s for s in sorted(required_skills) if s and s in have_skills]
    missing = [s for s in sorted(required_skills) if s and s not in have_skills]

    total = len(required_skills) or 1
    score = 100.0 * len(matched) / total

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "skill_match_score": round(score, 1),
    }


def _infer_skill_gap_text(job_role: str, resume_text: str) -> Dict[str, Any]:
    extract = _extract_skill_matches(job_role, resume_text)
    missing_skills = extract["missing_skills"]

    if not missing_skills:
        missing_skills = ["Advanced system design", "Scalable architecture", "CI/CD pipelines"]

    learning_topics = [f"Learn and practice {skill}" for skill in missing_skills[:5]]
    resume_improvements = [f"Add concrete examples of {skill} usage in your resume." for skill in missing_skills[:3]]

    return {
        "reasoning": FALLBACK_REASON,
        "missing_skills": missing_skills,
        "learning_topics": learning_topics,
        "resume_improvements": resume_improvements,
    }


def _infer_interview_questions(job_role: str, resume_text: str) -> List[str]:
    base = [
        f"Explain your experience with {job_role} in previous projects.",
        "Describe a technical challenge you faced and how you resolved it.",
        "How do you ensure your services are reliable and scalable?",
        "When does it make sense to use Docker and container orchestration?",
        "How do you test and validate your backend APIs before release?",
    ]
    extra = []
    for key in re.findall(r"[A-Za-z0-9\+\-#_]+", job_role):
        if key.lower() not in {w.lower() for w in extra}:
            extra.append(f"What is your hands-on experience with {key}?" )
        if len(extra) >= 5:
            break
    return list(dict.fromkeys(base + extra))[:12]


def _infer_mock_answers(questions: List[str], resume_text: str) -> List[Dict[str, str]]:
    resume_keywords = [k for k in re.findall(r"[A-Za-z0-9\+\-#_]+", resume_text) if len(k) > 2]
    resume_keywords = list(dict.fromkeys([k for k in resume_keywords]))[:10]
    answers = []

    for i, q in enumerate(questions[:5]):
        keyword = resume_keywords[i % len(resume_keywords)] if resume_keywords else "relevant experience"
        answers.append(
            {
                "question": q,
                "answer": (
                    f"In my recent project work with {keyword}, I took ownership of the end-to-end delivery. "
                    "Specifically, I defined scope, designed a solution, and implemented tests. "
                    "I then iterated based on feedback and production metrics. "
                    "This demonstrates the skills and consistency I bring to similar roles."
                ),
            }
        )
    return answers


def _chat_json(system: str, user: str, *, model: str | None = None) -> Dict[str, Any]:
    """
    Ask the model for JSON-only output using Gemini.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    if model is None:
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    prompt = f"{system}\n\nUSER:\n{user}\n\nRemember: respond with pure JSON only."

    # Preferred new package
    try:
        from google.genai import Client as GeminiClient

        client = GeminiClient(api_key=api_key)
        resp = client.models.generate_content(model=model, contents=prompt)

        text_parts = []
        for candidate in getattr(resp, "candidates", []) or []:
            content = getattr(candidate, "content", None)
            if content:
                for part in getattr(content, "parts", []) or []:
                    if getattr(part, "text", None):
                        text_parts.append(part.text)
        if not text_parts and hasattr(resp, "text"):
            text_parts.append(resp.text)

        text = "".join(text_parts).strip()
        data = _safe_json_loads(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        # Fallback to older deprecated package for compatibility
        try:
            import google.generativeai as genai_old

            genai_old.configure(api_key=api_key)
            gemini_model = genai_old.GenerativeModel(model)
            old_resp = gemini_model.generate_content(prompt)
            text = getattr(old_resp, "text", "") or ""
            data = _safe_json_loads(text)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}


def analyze_resume(resume_text: str, job_role: str) -> Dict[str, Any]:
    """
    Analyze the resume against the job role and extract strengths + areas to improve.
    """
    system = (
        "You are an AI Interview & Skill Gap Analysis Agent.\n"
        "Think step-by-step BEFORE answering, but return ONLY valid JSON.\n"
        "JSON schema:\n"
        "{\n"
        '  "reasoning": "string (short, high-level)",\n'
        '  "strengths": ["string", ...],\n'
        '  "likely_required_skills": ["string", ...],\n'
        '  "resume_skills": ["string", ...],\n'
        '  "improvement_suggestions": ["string", ...]\n'
        "}\n"
    )
    user = f"Job role:\n{job_role}\n\nResume:\n{resume_text}\n"
    return _chat_json(system, user)


def generate_questions(resume_text: str, job_role: str) -> List[str]:
    """
    Generate targeted interview questions for the candidate and role.
    """
    system = (
        "You generate interview questions.\n"
        "Think step-by-step BEFORE answering, but return ONLY valid JSON.\n"
        "JSON schema:\n"
        '{ "reasoning": "string (short, high-level)", "questions": ["string", ...] }\n'
        "Rules:\n"
        "- Questions must be role-specific and refer to resume experience when possible.\n"
        "- Include a mix: technical, behavioral, system design/project deep-dive.\n"
        "- Return 10-15 questions.\n"
    )
    user = f"Job role:\n{job_role}\n\nResume:\n{resume_text}\n"
    data = _chat_json(system, user)
    questions = [q for q in data.get("questions", []) if isinstance(q, str) and q.strip()]
    if not questions:
        questions = _infer_interview_questions(job_role, resume_text)
    return questions


def detect_skill_gap(resume_text: str, job_role: str) -> Dict[str, Any]:
    """
    Detect missing skills and produce learning topics to close the gap.
    """
    system = (
        "You detect skill gaps between a resume and a job role.\n"
        "Think step-by-step BEFORE answering, but return ONLY valid JSON.\n"
        "JSON schema:\n"
        "{\n"
        '  "reasoning": "string (short, high-level)",\n'
        '  "missing_skills": ["string", ...],\n'
        '  "learning_topics": ["string", ...],\n'
        '  "resume_improvements": ["string", ...]\n'
        "}\n"
        "Rules:\n"
        "- Missing skills should be concrete (tools, concepts, frameworks).\n"
        "- Learning topics should be actionable (what to study/build).\n"
        "- Resume improvements should be specific (what to add/change).\n"
    )
    user = f"Job role:\n{job_role}\n\nResume:\n{resume_text}\n"
    data = _chat_json(system, user)
    if not data or not data.get("missing_skills"):
        data = _infer_skill_gap_text(job_role, resume_text)
    return data


def generate_mock_answers(
    resume_text: str, job_role: str, questions: List[str]
) -> List[Dict[str, str]]:
    """
    Generate strong mock answers to the provided interview questions.
    """
    system = (
        "You generate concise, high-quality mock interview answers.\n"
        "Think step-by-step BEFORE answering, but return ONLY valid JSON.\n"
        "JSON schema:\n"
        "{\n"
        '  "reasoning": "string (short, high-level)",\n'
        '  "qa": [ { "question": "string", "answer": "string" }, ... ]\n'
        "}\n"
        "Rules:\n"
        "- Answers must be tailored to the resume.\n"
        "- Use STAR format where appropriate.\n"
        "- Keep each answer 4-8 sentences.\n"
    )
    user = (
        f"Job role:\n{job_role}\n\nResume:\n{resume_text}\n\n"
        f"Questions:\n{json.dumps(questions, ensure_ascii=False)}\n"
    )
    data = _chat_json(system, user)
    qa = data.get("qa", [])
    cleaned: List[Dict[str, str]] = []
    if isinstance(qa, list):
        for item in qa:
            if not isinstance(item, dict):
                continue
            q = item.get("question")
            a = item.get("answer")
            if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
                cleaned.append({"question": q.strip(), "answer": a.strip()})

    if not cleaned:
        inferred_questions = _infer_interview_questions(job_role, resume_text)
        cleaned = _infer_mock_answers(inferred_questions, resume_text)

    return cleaned


def run_agent(resume_text: str, job_role: str) -> AgentOutputs:
    """
    Orchestrate the full workflow:
    analyze -> questions -> skill gaps -> mock answers
    """
    analysis = analyze_resume(resume_text, job_role)
    questions = generate_questions(resume_text, job_role)
    gap = detect_skill_gap(resume_text, job_role)
    mock_answers = generate_mock_answers(resume_text, job_role, questions[:10])

    reasoning_parts = [
        analysis.get("reasoning", ""),
        gap.get("reasoning", ""),
    ]
    reasoning = " | ".join([p for p in reasoning_parts if isinstance(p, str) and p.strip()])
    fallback_used = FALLBACK_REASON.lower() in reasoning.lower()

    metrics = _extract_skill_matches(job_role, resume_text)

    return AgentOutputs(
        interview_questions=questions,
        skill_gaps=[s for s in gap.get("missing_skills", []) if isinstance(s, str) and s.strip()],
        suggested_learning_topics=[
            t for t in gap.get("learning_topics", []) if isinstance(t, str) and t.strip()
        ],
        mock_interview_answers=mock_answers,
        reasoning=reasoning or "Compared resume signals to role requirements and prioritized gaps.",
        fallback_used=fallback_used,
        matched_skills=metrics.get("matched_skills", []),
        missing_skills=metrics.get("missing_skills", []),
        skill_match_score=metrics.get("skill_match_score", 0.0),
    )
