"""
Standalone PDF extraction logic for V2.

This module does not depend on reference.py/reference_endpoint.py.
It uses Gemini directly and returns structured JSON inferred from:
- uploaded PDF document
- user instructions
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from local .env file (same folder as this module).
load_dotenv(dotenv_path=Path(__file__).with_name(".env"))


DEFAULT_MODEL = os.getenv("DOCUMENT_EXTRACTION_MODEL", "gemini-2.5-pro")
FILE_PROCESSING_TIMEOUT_SECONDS = int(os.getenv("GEMINI_FILE_PROCESSING_TIMEOUT", "300"))


def validate_api_key() -> str:
    """Validate and return API key from env."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        raise RuntimeError(
            "API key not configured. Set GOOGLE_API_KEY or GEMINI_API_KEY."
        )
    return api_key.strip()


def _extract_json_from_text(text: str) -> Dict[str, Any]:
    """
    Parse JSON from model output.
    Handles pure JSON and fenced code block JSON.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("Model returned empty response.")

    # Try direct parse first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        return {"data": parsed}
    except json.JSONDecodeError:
        pass

    # Try fenced code block extraction
    if "```" in text:
        chunks = text.split("```")
        for chunk in chunks:
            cleaned = chunk.strip()
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
            if not cleaned:
                continue
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    return parsed
                return {"data": parsed}
            except json.JSONDecodeError:
                continue

    raise ValueError("Failed to parse valid JSON from model response.")


def _build_metering(response: Any, model_name: str) -> Dict[str, Any]:
    """
    Build metering in the same shape as other providers (e.g. Together AI):

        provider, model, prompt_tokens, completion_tokens, total_tokens

    `total_tokens` is always prompt_tokens + completion_tokens so totals stay
    consistent with simple billing math (like your Together AI responses).

    Note: Gemini also reports `total_token_count`, which can be larger because it
    may count internal processing; that value is not used for `total_tokens` here.
    """
    usage = getattr(response, "usage_metadata", None)

    prompt_tokens = 0
    completion_tokens = 0
    if usage is not None:
        prompt_tokens = int(
            getattr(usage, "prompt_token_count", None)
            or getattr(usage, "prompt_tokens", None)
            or 0
        )
        completion_tokens = int(
            getattr(usage, "candidates_token_count", None)
            or getattr(usage, "completion_tokens", None)
            or 0
        )

    # Same convention as Together-style metering: total = prompt + completion
    total_tokens = prompt_tokens + completion_tokens

    return {
        "provider": "google-gemini",
        "model": model_name,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _upload_pdf_sync(file_bytes: bytes, filename: str) -> Optional[Any]:
    """Upload PDF to Gemini File API and return file handle if available."""
    api_key = validate_api_key()
    genai.configure(api_key=api_key)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        uploaded_file = genai.upload_file(path=tmp_path, mime_type="application/pdf")
        deadline = time.monotonic() + FILE_PROCESSING_TIMEOUT_SECONDS

        while uploaded_file.state.name == "PROCESSING":
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.5)
            uploaded_file = genai.get_file(uploaded_file.name)

        if uploaded_file.state.name == "FAILED":
            return None

        return uploaded_file
    except Exception:
        return None
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


async def _upload_pdf(file_bytes: bytes, filename: str) -> Optional[Any]:
    """Run blocking upload on thread pool."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: _upload_pdf_sync(file_bytes, filename))


async def extract_pdf_to_structured_json(
    document_bytes: bytes,
    filename: str,
    instructions: Optional[str] = None,
    use_file_api: bool = True,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract structured JSON from PDF bytes + instructions."""
    if not document_bytes:
        raise ValueError("Document is empty.")

    api_key = validate_api_key()
    genai.configure(api_key=api_key)

    chosen_model = model_name or DEFAULT_MODEL
    model = genai.GenerativeModel(chosen_model)

    user_instructions = (instructions or "").strip()
    system_prompt = (
        "You are a document extraction engine.\n"
        "Task: extract structured data from the provided PDF.\n"
        "Requirements:\n"
        "1) Infer an appropriate JSON structure from the document and instructions.\n"
        "2) Return valid JSON only.\n"
        "3) Do not include markdown, code fences, comments, or explanations.\n"
        "4) Use null for unknown values.\n"
    )
    if user_instructions:
        system_prompt += f"\nUser instructions:\n{user_instructions}\n"

    contents = [system_prompt]

    uploaded_file = None
    if use_file_api:
        uploaded_file = await _upload_pdf(document_bytes, filename)

    if uploaded_file is not None:
        contents.append(uploaded_file)
    else:
        contents.append({"mime_type": "application/pdf", "data": document_bytes})

    response = await asyncio.to_thread(model.generate_content, contents)
    response_text = getattr(response, "text", None) or ""
    extracted_json = _extract_json_from_text(response_text)
    metering = _build_metering(response=response, model_name=chosen_model)

    return {
        "extracted_json": extracted_json,
        "metering": metering,
        "metadata": {
            "model": chosen_model,
            "used_file_api": uploaded_file is not None,
            "filename": filename,
            "mime_type": "application/pdf",
        },
    }

