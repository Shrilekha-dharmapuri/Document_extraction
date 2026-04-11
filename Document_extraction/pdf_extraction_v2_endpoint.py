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

HARDCODED_INSTRUCTIONS = """
Extract this PDF as an invoice and return valid JSON only.

Return a single JSON object with:
- document_type
- invoice_header
- seller
- buyer
- shipping_details
- payment_details
- line_items
- totals
- taxes
- dates
- additional_fields
- extraction_notes

Rules:
1) Set document_type to "invoice".
2) Extract common invoice fields: invoice number/date, PO number, currency, due date.
3) Extract seller and buyer details (name, address, tax ids, contact info if present).
4) Extract line items with quantity, unit price, tax, and line total.
5) Extract totals: subtotal, tax totals, grand total, amount in words, balance due.
6) Normalize dates to YYYY-MM-DD when possible.
7) Keep numeric values as numbers where possible.
8) Use null for missing fields.
9) Do not hallucinate. Do not include markdown or explanations.
""".strip()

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

    use_file_api = str(use_gemini_file_api).strip().lower() in {"true", "1", "yes", "on"}
    try:
        extraction_result = await extract_pdf_to_structured_json(
            document_bytes=document_bytes,
            filename=document.filename or "document.pdf",
            instructions=HARDCODED_INSTRUCTIONS,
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
                "instructions_source": "hardcoded",
                "json_schema_used": False,
            },
            "extracted_json": extraction_result.get("extracted_json"),
            "metering": extraction_result.get("metering"),
            "metadata": extraction_result.get("metadata"),
        }
    )


app.include_router(router)

