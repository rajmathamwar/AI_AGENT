# AI Interview & Skill Gap Analysis Agent

## Project Overview
This project is a simple, professional-style Python AI Agent that analyzes a **resume** against a **job role** and automatically produces:
- Interview questions
- Skill gap analysis (missing skills)
- Suggested learning topics
- Mock interview answers

It uses the **OpenAI API**, follows a **modular architecture**, and exposes a **CLI interface**.

## Architecture
- `main.py`: CLI entrypoint (collects input, runs the agent, prints results)
- `agent.py`: Agent logic (OpenAI calls + orchestration)
  - `analyze_resume()`
  - `generate_questions()`
  - `detect_skill_gap()`
  - `generate_mock_answers()`
- `web_app.py`: FastAPI backend + web UI routes
- `parsing.py`: Resume file parsing (PDF/DOCX → text)
- `evaluation.py`: Simulated evaluation + scoring (1–10,000)

## How To Run
1) Create a virtual environment (optional but recommended).

2) Install dependencies:
```bash
pip install -r requirements.txt
```

3) Set your API key:
- Copy `.env.example` to `.env`
- Put your key in `.env`:
```
OPENAI_API_KEY=your_api_key_here
```

4) Run the CLI:
```bash
python main.py
```

5) Run the evaluation:
```bash
python evaluation.py
```

6) Run the web UI (frontend + backend):
```bash
python web_app.py
```
Then open `http://127.0.0.1:8000/` and either paste resume text or upload a `.pdf` / `.docx`.

## Example Prompts
**Job role:**
> Backend Python Developer (FastAPI, Postgres, Docker, AWS)

**Resume text (paste; end with `END`):**
> Built REST APIs in Flask, used PostgreSQL, deployed small services with Docker, wrote unit tests...

## Performance Metrics
`evaluation.py` prints:
- Accuracy (%)
- Speed (%)
- Task completion (%)
- Final score: `X / 10000`

Score formula:
\[
\text{Score} =
(\text{Accuracy} \times 4000) +
(\text{Response Speed} \times 3000) +
(\text{Task Completion} \times 3000)
\]

## Benchmark vs Claude
Comparison on common tasks (typical expectation; depends on model/version and network conditions):

| Task | My Agent | Claude |
|------|----------|--------|
| Generate questions | Faster | Slower |
| Skill gap analysis | Better | Average |
| Documentation | Good | Excellent |

