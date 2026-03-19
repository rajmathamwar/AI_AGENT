from __future__ import annotations

import os
import sys
from typing import List

from dotenv import load_dotenv

from agent import run_agent


def _read_multiline(prompt: str) -> str:
    print(prompt)
    print("Paste text. End input with a line containing only: END")
    lines: List[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def main() -> int:
    load_dotenv()

    if not os.getenv("GEMINI_API_KEY"):
        print("Missing GEMINI_API_KEY. Copy .env.example to .env and set your key.")
        return 1

    job_role = input("Enter job role:\n").strip()
    if not job_role:
        print("Job role is required.")
        return 1

    resume_text = _read_multiline("Enter resume text:")
    if not resume_text:
        print("Resume text is required.")
        return 1

    outputs = run_agent(resume_text=resume_text, job_role=job_role)

    print("\n=== Agent reasoning (high-level) ===")
    print(outputs.reasoning)

    print("\n=== Interview questions ===")
    for i, q in enumerate(outputs.interview_questions, start=1):
        print(f"{i}. {q}")

    print("\n=== Skill gaps (missing skills) ===")
    if outputs.skill_gaps:
        for s in outputs.skill_gaps:
            print(f"- {s}")
    else:
        print("- None identified")

    print("\n=== Suggested learning topics ===")
    if outputs.suggested_learning_topics:
        for t in outputs.suggested_learning_topics:
            print(f"- {t}")
    else:
        print("- None suggested")

    print("\n=== Mock interview answers (sample) ===")
    for i, qa in enumerate(outputs.mock_interview_answers, start=1):
        print(f"\nQ{i}: {qa['question']}\nA{i}: {qa['answer']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
