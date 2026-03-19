from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

from docx import Document
from pypdf import PdfReader


class UnsupportedFileTypeError(ValueError):
    pass


def _ext(filename: Optional[str]) -> str:
    if not filename:
        return ""
    return Path(filename).suffix.lower().lstrip(".")


def extract_text_from_pdf_bytes(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        txt = txt.strip()
        if txt:
            parts.append(txt)
    return "\n\n".join(parts).strip()


def extract_text_from_docx_bytes(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    parts: list[str] = []
    for p in doc.paragraphs:
        txt = (p.text or "").strip()
        if txt:
            parts.append(txt)
    return "\n".join(parts).strip()


def extract_resume_text(filename: Optional[str], data: bytes) -> str:
    """
    Extract resume text from supported file types.

    Supported:
    - PDF (.pdf)
    - DOCX (.docx)
    """
    kind = _ext(filename)
    if kind == "pdf":
        return extract_text_from_pdf_bytes(data)
    if kind == "docx":
        return extract_text_from_docx_bytes(data)
    raise UnsupportedFileTypeError("Unsupported file type. Upload a .pdf or .docx file.")

