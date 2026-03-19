from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from agent import run_agent
from parsing import UnsupportedFileTypeError, extract_resume_text

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

load_dotenv()

app = FastAPI(title="AI Interview & Skill Gap Agent")

if not TEMPLATES_DIR.exists():
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
if not STATIC_DIR.exists():
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    if not os.getenv("GEMINI_API_KEY"):
        warning = "GEMINI_API_KEY is not set. The UI will not be able to call the agent."
    else:
        warning = ""
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "warning": warning,
        },
    )


@app.post("/api/analyze")
async def analyze(payload: Dict[str, Any]) -> JSONResponse:
    job_role = str(payload.get("job_role", "")).strip()
    resume_text = str(payload.get("resume_text", "")).strip()

    if not job_role or not resume_text:
        raise HTTPException(status_code=400, detail="job_role and resume_text are required.")

    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured on the server.")

    try:
        outputs = run_agent(resume_text=resume_text, job_role=job_role)
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    return JSONResponse(
        {
            "reasoning": outputs.reasoning,
            "interview_questions": outputs.interview_questions,
            "skill_gaps": outputs.skill_gaps,
            "suggested_learning_topics": outputs.suggested_learning_topics,
            "mock_interview_answers": outputs.mock_interview_answers,
            "fallback_used": outputs.fallback_used,
            "matched_skills": outputs.matched_skills,
            "missing_skills": outputs.missing_skills,
            "skill_match_score": outputs.skill_match_score,
        }
    )


@app.post("/api/analyze-upload")
async def analyze_upload(
    job_role: str = Form(...),
    resume_file: UploadFile = File(...),
) -> JSONResponse:
    job_role = (job_role or "").strip()
    if not job_role:
        raise HTTPException(status_code=400, detail="job_role is required.")

    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured on the server.")

    data = await resume_file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")

    try:
        resume_text = extract_resume_text(resume_file.filename, data)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not resume_text:
        raise HTTPException(status_code=400, detail="Could not extract text from the uploaded file.")

    try:
        outputs = run_agent(resume_text=resume_text, job_role=job_role)
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    return JSONResponse(
        {
            "reasoning": outputs.reasoning,
            "interview_questions": outputs.interview_questions,
            "skill_gaps": outputs.skill_gaps,
            "suggested_learning_topics": outputs.suggested_learning_topics,
            "mock_interview_answers": outputs.mock_interview_answers,
            "resume_text_preview": resume_text[:1200],
            "fallback_used": outputs.fallback_used,
            "matched_skills": outputs.matched_skills,
            "missing_skills": outputs.missing_skills,
            "skill_match_score": outputs.skill_match_score,
        }
    )


def create_app() -> FastAPI:
    """Factory for ASGI servers."""
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=True)

