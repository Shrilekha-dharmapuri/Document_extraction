"""
PDF Extraction V2 FastAPI endpoint.

Version 2 behavior:
- Accepts only PDF document uploads
- Accepts instructions text
- Does NOT accept json_schema
- Returns AI-generated structured JSON based on the uploaded PDF + instructions
"""

from __future__ import annotations

from typing import Dict, Optional

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pdf_extraction_v2_logic import extract_pdf_to_structured_json, validate_api_key


router = APIRouter(
    tags=["PDF Extraction V2"],
)

app = FastAPI(
    title="PDF Extraction API V2",
    description=(
        "Extract structured JSON from uploaded PDF documents using instructions. "
        "No JSON schema required."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


def _is_pdf(filename: Optional[str], content_type: Optional[str]) -> bool:
    """Validate that incoming file is PDF by content-type or extension."""
    if content_type and content_type.lower() == "application/pdf":
        return True
    if filename and filename.lower().endswith(".pdf"):
        return True
    return False


@router.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "service": "pdf-extraction-v2"}


@router.post("/pdf-extraction-v2")
async def pdf_extraction_v2(
    document: UploadFile = File(..., description="PDF document file"),
    instructions: Optional[str] = Form(
        None, description="Extraction instructions text (optional)"
    ),
    use_gemini_file_api: str = Form(
        "true", description="Upload PDF to Gemini File API before extraction"
    ),
) -> JSONResponse:
    """
    V2 endpoint:
    - `document` (required, PDF only)
    - `instructions` (optional)
    - no `json_schema`
    """
    try:
        validate_api_key()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "API key not configured", "message": str(exc)},
        ) from exc

    if not _is_pdf(document.filename, document.content_type):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "Invalid document type",
                "message": "Only PDF files are supported in v2.",
            },
        )

    try:
        document_bytes = await document.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Failed to read document", "message": str(exc)},
        ) from exc

    if not document_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Empty file", "message": "Uploaded PDF is empty."},
        )

    instructions_text = (instructions or "").strip()

    use_file_api = str(use_gemini_file_api).strip().lower() in {"true", "1", "yes", "on"}
    try:
        extraction_result = await extract_pdf_to_structured_json(
            document_bytes=document_bytes,
            filename=document.filename or "document.pdf",
            instructions=instructions_text,
            use_file_api=use_file_api,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Invalid input", "message": str(exc)},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Extraction failed", "message": str(exc)},
        ) from exc

    return JSONResponse(
        content={
            "success": True,
            "version": "v2",
            "input": {
                "filename": document.filename or "document.pdf",
                "mime_type": "application/pdf",
                "has_instructions": bool(instructions_text),
                "json_schema_used": False,
            },
            "extracted_json": extraction_result.get("extracted_json"),
            "metadata": extraction_result.get("metadata"),
        }
    )


app.include_router(router)

