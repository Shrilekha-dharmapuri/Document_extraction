import asyncio
import logging
from datetime import datetime
import uvicorn
import os
import uuid
import hashlib
import json
import re
from html import unescape as html_unescape
from fastapi import FastAPI, HTTPException, Body, Request, UploadFile, File, Form, status
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from dataclasses import dataclass
from enquiry_extraction import process_json_thread, repair_json_string
from email_generation import generate_email, generate_response, generate_forwarded_message, revise_forwarded_message, EmailGenerationRequest, EmailRefinementRequest, EmailReplyRequest, ReplyRefinementRequest, ForwardEmailRequest, ForwardRefinementRequest, CompositionEmailResponse, ReplyForwardEmailResponse, EmailResponse, MeteringInfo as EmailMeteringInfo
from organization_classifier import ProcessEmailResponse,process_email,ContactDetails,ProcessedEmail, OrganizationInfo, ProcessEmailErrorResponse, ProcessEmailResponse, ProcessEmailRequest, ProcessEmailSuccessResponse
from image_extraction_AI import get_image_extraction_agent
from s3_utils import upload_image_to_s3, download_s3_object
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Tuple
# Import freight document extractor
from freight_extraction.freight_document_extractor import FreightDocumentExtractorAgent
from freight_extraction.generic_document_extractor import GenericDocumentExtractor
from document_type_repository import (
    get_document_type_id_for_classification,
    get_document_type_id_for_rates_subtype,
    get_instructions_schema_and_meta,
)
from email_thread_classifier import classify_email_thread, classify_rates_subtype
from port_code_resolver import resolve_port_codes
from port_db_resolver import port_db_resolver
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("worldzone_unified_api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("worldzone_unified_api")

# Load environment variables
load_dotenv()
logger.info("Environment variables loaded")

# Initialize FastAPI app
app = FastAPI(
    title="WorldZone Unified API",
    description="Unified API for Email Services and Freight Enquiry Extraction",
    version="1.0.0"
)
# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)
logger.info("CORS middleware configured")


class MeteringInfo(BaseModel):
    """Metering information from AI provider"""
    provider: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


class ProcessThreadResponse(BaseModel):
    """Response model for /api/process-thread with metering (same shape as other endpoints)."""
    success: bool
    thread_id: str
    entities: dict
    metering: Optional[MeteringInfo] = None


# ==================== Freight Document Extractor Setup ====================

@dataclass
class AgentTask:
    """Task structure for agent execution."""
    task_id: str
    session_id: str
    task_name: str
    task_type: str
    task_data: Dict[str, Any]

@dataclass  
class AgentResult:
    """Result structure from agent execution."""
    success: bool
    agent_name: str
    task_id: str
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    execution_time_ms: int = 0

# Initialize the extractor agent (singleton)
extractor_agent: Optional[FreightDocumentExtractorAgent] = None

def get_extractor_agent() -> FreightDocumentExtractorAgent:
    """Get or initialize the extractor agent."""
    global extractor_agent
    if extractor_agent is None:
        extractor_agent = FreightDocumentExtractorAgent()
    return extractor_agent

def _make_serializable(obj: Any) -> Any:
    """Recursively convert objects to JSON-serializable formats."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items() if k != "usage_metadata"}
    if isinstance(obj, list):
        return [_make_serializable(i) for i in obj]
    if hasattr(obj, "to_dict"):
        return _make_serializable(obj.to_dict())
    if "UsageMetadata" in str(type(obj)):
        return None  # Specifically exclude this as it causes issues
    return obj

def get_mime_type(filename: str, content_type: Optional[str] = None) -> str:
    """
    Determine MIME type from filename or content type.
    
    Args:
        filename: File name
        content_type: Content-Type header value
        
    Returns:
        MIME type string
    """
    if content_type:
        return content_type
    
    # Map file extensions to MIME types
    extension = Path(filename).suffix.lower()
    mime_map = {
        '.pdf': 'application/pdf',
        '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        '.doc': 'application/msword',
        '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        '.xls': 'application/vnd.ms-excel',
        '.csv': 'text/csv',
        '.json': 'application/json',
        '.txt': 'text/plain',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.gif': 'image/gif',
        '.webp': 'image/webp',
        '.eml': 'message/rfc822',
    }
    
    return mime_map.get(extension, 'application/octet-stream')

# Max time to wait for Gemini File API to finish processing (seconds). Prevents infinite hang.
GEMINI_FILE_PROCESSING_TIMEOUT_SECONDS = int(os.getenv("GEMINI_FILE_PROCESSING_TIMEOUT", "300"))

def _upload_to_gemini_file_api_sync(
    file_bytes: bytes,
    mime_type: str,
    filename: str,
    processing_timeout_seconds: int = GEMINI_FILE_PROCESSING_TIMEOUT_SECONDS,
) -> Optional[str]:
    """
    Synchronous upload + wait. Must be run off the event loop (e.g. via asyncio.to_thread).
    """
    import time
    import tempfile
    import os as os_module

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        return None

    import google.generativeai as genai
    genai.configure(api_key=api_key)

    with tempfile.NamedTemporaryFile(delete=False, suffix=os_module.path.splitext(filename)[1]) as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        uploaded_file = genai.upload_file(path=tmp_path, mime_type=mime_type)
        deadline = time.monotonic() + processing_timeout_seconds
        while uploaded_file.state.name == "PROCESSING":
            if time.monotonic() >= deadline:
                logger.warning(
                    f"⚠️ Gemini File API still PROCESSING after {processing_timeout_seconds}s; "
                    "falling back to inline bytes. Set GEMINI_FILE_PROCESSING_TIMEOUT to increase wait."
                )
                return None
            time.sleep(0.5)
            uploaded_file = genai.get_file(uploaded_file.name)

        if uploaded_file.state.name == "FAILED":
            raise ValueError(f"File upload failed: {uploaded_file.state}")

        return uploaded_file.uri or uploaded_file.name
    finally:
        try:
            os_module.unlink(tmp_path)
        except Exception:
            pass


async def upload_to_gemini_file_api(
    file_bytes: bytes,
    mime_type: str,
    filename: str
) -> Optional[str]:
    """
    Upload file to Gemini File API and return file URI.
    Runs blocking upload/poll in a thread so the event loop is not blocked.
    If the file stays in PROCESSING longer than GEMINI_FILE_PROCESSING_TIMEOUT, returns None
    (extraction will use inline file bytes instead).

    This is optional but recommended for PDFs to enable caching and optimization.

    Args:
        file_bytes: File content as bytes
        mime_type: MIME type of the file
        filename: Original filename

    Returns:
        Gemini File API URI or None if upload fails or times out
    """
    try:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: _upload_to_gemini_file_api_sync(file_bytes, mime_type, filename),
        )
    except Exception as e:
        logger.warning(f"⚠️ Gemini File API upload failed: {e}")
        return None

def compute_file_hash(file_bytes: bytes) -> str:
    """Compute SHA256 hash of file for caching."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]

# ==================== End Freight Document Extractor Setup ====================

@app.get("/")
async def root():
    logger.info("Root endpoint accessed")
    return {
        "message": "WorldZone Unified API is running",
        "services": {
            "Email Services": {
                "endpoints": [
                    "/generate-email",
                    "/refine-email", 
                    "/generate-reply",
                    "/refine-reply",
                    "/generate-forward",
                    "/refine-forward",
                    "/api/process-thread",
                    "/process-email",
                    "/extract-schema",
                    "/imageExtraction",
                    "/imageExtraction-test",
                    "/vcard-extraction",
                    "/extract-image-key",
                    "/health"
                ]
            },
            "Freight Document Extraction": {
                "endpoints": [
                    "/document-extractor",
                    "/document-extractor/batch"
                ]
            },
            "Generic Document Extraction": {
                "endpoints": [
                    "/generic-document-extractor"
                ],
                "description": "Extract data from ANY document type using custom instructions and JSON schema"
            }
        },
        "documentation": "/docs"
    }

@app.post("/generate-email", response_model=CompositionEmailResponse)
async def api_generate_email(request: EmailGenerationRequest):
    """
    Generate a new email based on provided context
    """
    logger.info("Received request to /generate-email endpoint")
    logger.debug(f"Context: {request.context[:100]}...")

    subject, content, usage_metadata = generate_email(request.context)

    logger.info(f"Successfully generated email with subject: \"{subject[:30]}...\"")
    logger.debug(f"Email content length: {len(content)}")
    
    # Extract metering from usage metadata
    model_name = get_together_ai_model()
    metering_dict = extract_metering_from_provider_response(
        usage_metadata,
        provider="together-ai",
        model=model_name
    )
    metering = EmailMeteringInfo(**metering_dict)

    return CompositionEmailResponse(subject=subject, content=content, metering=metering)

@app.post("/refine-email", response_model=CompositionEmailResponse)
async def api_refine_email(request: EmailRefinementRequest):
    """
    Refine an existing email based on refinement instructions
    """
    logger.info("Received request to /refine-email endpoint")
    logger.debug(
        f"Previous email length: {len(request.previous_email)}, Refinement instructions: {request.refinement_instructions[:100]}...")

    subject, content, usage_metadata = generate_email(None, request.previous_email, request.refinement_instructions)

    logger.info(f"Successfully refined email with subject: \"{subject[:30]}...\"")
    logger.debug(f"Refined email content length: {len(content)}")
    
    # Extract metering from usage metadata
    model_name = get_together_ai_model()
    metering_dict = extract_metering_from_provider_response(
        usage_metadata,
        provider="together-ai",
        model=model_name
    )
    metering = EmailMeteringInfo(**metering_dict)

    return CompositionEmailResponse(subject=subject, content=content, metering=metering)

@app.post("/generate-reply", response_model=ReplyForwardEmailResponse)
async def generate_reply(request: EmailReplyRequest):
    """Generate a response to an incoming email"""
    logger.info("Received request to /generate-reply endpoint")

    if not request.incoming_email.strip():
        logger.warning("Empty incoming email received")
        raise HTTPException(status_code=400, detail="Incoming email cannot be empty")

    logger.info("Generating email response")
    email_content, usage_metadata = generate_response(request.incoming_email)
    logger.info("Response generated successfully")
    
    # Extract metering from usage metadata
    model_name = get_together_ai_model()
    metering_dict = extract_metering_from_provider_response(
        usage_metadata,
        provider="together-ai",
        model=model_name
    )
    metering = EmailMeteringInfo(**metering_dict)

    return ReplyForwardEmailResponse(content=email_content, metering=metering)

@app.post("/refine-reply", response_model=ReplyForwardEmailResponse)
async def refine_reply(request: ReplyRefinementRequest):
    """Refine a previously generated email response"""
    logger.info("Received request to /refine-reply endpoint")

    if not request.previous_response.strip():
        logger.warning("Empty previous response received")
        raise HTTPException(status_code=400, detail="Previous response cannot be empty")

    if not request.refinement_instructions.strip():
        logger.warning("Empty refinement instructions received")
        raise HTTPException(status_code=400, detail="refinement_instructions cannot be empty")

    logger.info("Refining email response")
    email_content, usage_metadata = generate_response(
        request.incoming_email,
        request.previous_response,
        request.refinement_instructions
    )
    logger.info("Response refined successfully")
    
    # Extract metering from usage metadata
    model_name = get_together_ai_model()
    metering_dict = extract_metering_from_provider_response(
        usage_metadata,
        provider="together-ai",
        model=model_name
    )
    metering = EmailMeteringInfo(**metering_dict)

    return ReplyForwardEmailResponse(content=email_content, metering=metering)

@app.post("/generate-forward", response_model=ReplyForwardEmailResponse)
async def create_forward(request: ForwardEmailRequest):
    """Generate a forwarded email based on the original email and context"""
    logger.info("Received request to generate forwarded email")
    logger.debug(f"Original email length: {len(request.original_email)}, Context length: {len(request.context_info)}")

    forwarded_content, usage_metadata = generate_forwarded_message(
        request.original_email,
        request.context_info
    )

    logger.info("Successfully returned generated forward email")
    
    # Extract metering from usage metadata
    model_name = get_together_ai_model()
    metering_dict = extract_metering_from_provider_response(
        usage_metadata,
        provider="together-ai",
        model=model_name
    )
    metering = EmailMeteringInfo(**metering_dict)
    
    return ReplyForwardEmailResponse(content=forwarded_content, metering=metering)

@app.post("/refine-forward", response_model=ReplyForwardEmailResponse)
async def revise_forward(request: ForwardRefinementRequest):
    """Revise a forwarded email based on previous content and refinement instructions"""
    logger.info("Received request to revise forwarded email")
    logger.debug(
        f"Previous content length: {len(request.previous_content)}, Refinement instructions length: {len(request.refinement_instructions)}")

    revised_content, usage_metadata = revise_forwarded_message(
        request.previous_content,
        request.refinement_instructions
    )

    logger.info("Successfully returned revised forward email")
    
    # Extract metering from usage metadata
    model_name = get_together_ai_model()
    metering_dict = extract_metering_from_provider_response(
        usage_metadata,
        provider="together-ai",
        model=model_name
    )
    metering = EmailMeteringInfo(**metering_dict)
    
    return ReplyForwardEmailResponse(content=revised_content, metering=metering)

@app.post("/api/process-thread", response_model=ProcessThreadResponse)
async def process_thread_endpoint(request: Request):
    """Endpoint to process a single thread for Sea, Air, or Land Freight based on transport_type."""
    try:
        json_data = await request.json()
        logging.info(f"Received request with JSON data")

        if not json_data:
            logging.error("No JSON data provided in request")
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "No JSON data provided"}
            )

        if not isinstance(json_data, dict):
            logging.error("Input must be a JSON object with transport_type and emails")
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Input must be a JSON object with transport_type and emails"}
            )

        transport_type = json_data.get("transport_type")
        emails = json_data.get("emails")

        if not transport_type:
            logging.error("Missing transport_type in request")
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Missing transport_type in request"}
            )

        if transport_type not in ["sea", "air", "land"]:
            logging.error(f"Invalid transport_type: {transport_type}")
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": f"Invalid transport_type: {transport_type}. Must be 'sea', 'air', or 'land'"}
            )

        if not isinstance(emails, list):
            logging.error("Emails must be an array of email objects")
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Emails must be an array of email objects"}
            )

        logging.info(f"Processing {transport_type} freight request with {len(emails)} emails")
        
        result = process_json_thread(emails, transport_type)
        
        # Extract metering from usage metadata (same as /generate-email and other endpoints)
        usage_metadata = result.get("usage_metadata")
        model_name = get_together_ai_model()
        metering_dict = extract_metering_from_provider_response(
            usage_metadata,
            provider="together-ai",
            model=model_name
        )
        metering = MeteringInfo(**metering_dict)
        logger.info(f"📊 Process thread metering - prompt: {metering_dict.get('prompt_tokens')}, completion: {metering_dict.get('completion_tokens')}, total: {metering_dict.get('total_tokens')}")

        logging.info(f"Successfully processed {transport_type} freight thread_id: {result['thread_id']}")
        return ProcessThreadResponse(
            success=True,
            thread_id=result["thread_id"],
            entities=result["entities"],
            metering=metering
        )
            
    except HTTPException as e:
        logging.error(f"API error: {str(e.detail)}")
        return JSONResponse(
            status_code=e.status_code,
            content={"success": False, "error": str(e.detail.get("message") if isinstance(e.detail, dict) else e.detail), "detail": e.detail if isinstance(e.detail, dict) else None}
        )
    except Exception as e:
        logging.error(f"Unexpected API error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": f"Unexpected error: {str(e)}"}
        )
        
@app.post("/process-email", response_model=ProcessEmailResponse)
async def process_email_endpoint(request: ProcessEmailRequest):
    """Process an email and extract information using agentic workflow."""
    try:
        # Convert Pydantic model to dict
        email_json = request.email_data.dict()
        
        # Process the email using the agentic workflow
        result = process_email(email_json)
        
        # Create response (Pydantic will handle validation)
        processed_email = ProcessedEmail(
            is_freight_forwarding=result["is_freight_forwarding"],
            organization_type=result["organization_type"],
            role_type=result["role_type"],
            contact_details=ContactDetails(**result["contact_details"]),
            organization_info=OrganizationInfo(**result["organization_info"])
        )
        
        # Extract metering from usage metadata
        usage_metadata = result.get("usage_metadata")
        metering = extract_metering_from_provider_response(
            usage_metadata,
            provider="together-ai",
            model="meta-llama/Llama-3.3-70B-Instruct-Turbo"
        )
        logger.info(f"📊 Process email metering - prompt: {metering.get('prompt_tokens')}, completion: {metering.get('completion_tokens')}, total: {metering.get('total_tokens')}")
        
        return ProcessEmailSuccessResponse(
            data=processed_email,
            metering=metering
        )
        
    except Exception as e:
        logger.error(f"Endpoint error: {str(e)}")
        return ProcessEmailErrorResponse(error=f"Failed to process email: {str(e)}")


class EmailDataForSchema(BaseModel):
    """Email data payload for /extract-schema."""
    message_id: Optional[str] = None
    latest_message: Optional[str] = None


class EmailInput(BaseModel):
    """Request body for /extract-schema."""
    email_data: EmailDataForSchema


class ExtractPortCodesRequest(BaseModel):
    """Request body for /extract-port-codes: list of port/city/region names (FCL)."""
    port_names: List[str] = Field(
        ...,
        description="Array of port/city/region names to resolve to UN/LOCODE (e.g. Apapa/Tincan, Africa EAF/WAF, DRC Congo)",
    )


class PortCodeResult(BaseModel):
    """Single port code result for /extract-port-codes response."""
    port_name: str = Field(..., description="Original port/city/region name from the request")
    port_code: Optional[str] = Field(None, description="UN/LOCODE 5-letter code (e.g. NGAPP); null if not found")
    db_port_name: Optional[str] = Field(None, description="Matched port name as stored in crm_port_master; null if unresolved")


class ExtractPortCodesResponse(BaseModel):
    """Response model for /extract-port-codes with results and metering."""
    success: bool = True
    results: List[PortCodeResult]
    metering: Optional[MeteringInfo] = None

@app.post(
    "/extract-port-codes",
    response_model=ExtractPortCodesResponse,
    tags=["Port Codes"],
    summary="Resolve port names to UN/LOCODE port codes",
    description="Resolve port/city/region names to official UN/LOCODE by querying the crm_port_master database using exactly/fuzzy matching. Request: `{ \"port_names\": [\"Apapa/Tincan\", ...] }`. Response: array of `{ port_name, port_code }`.",
)
async def extract_port_codes_endpoint(request: ExtractPortCodesRequest):
    """
    Resolve port/city/region names to UN/LOCODE-style port codes for FCL rates.

    **Request body:** `{ "port_names": ["KAMPONG SOAM (SIHANOUKVILLE)", "MANILA (NORTH)", ...] }`

    **Response:** Array of objects: `[{ "port_name": "...", "port_code": "KOS" }, ...]`
    - `port_code` may be null if no code could be determined.
    """
    try:
        if not request.port_names:
            model_name = os.getenv("PORT_LLM_FALLBACK_MODEL", "gemini-2.5-flash")
            metering_dict = extract_metering_from_provider_response(None, provider="google", model=model_name)
            return ExtractPortCodesResponse(results=[], metering=MeteringInfo(**metering_dict))
        
        # Run resolver in thread pool since DB queries are synchronous
        loop = asyncio.get_event_loop()
        results, usage_metadata = await loop.run_in_executor(None, port_db_resolver.resolve_ports_batch, request.port_names)
        
        model_name = os.getenv("PORT_LLM_FALLBACK_MODEL", "gemini-2.5-flash")
        metering_dict = extract_metering_from_provider_response(
            usage_metadata,
            provider="google",
            model=model_name
        )
        metering = MeteringInfo(**metering_dict)
        logger.info(f"📊 extract-port-codes resolved {len(results)} port(s) - prompt: {metering_dict.get('prompt_tokens')}, completion: {metering_dict.get('completion_tokens')}, total: {metering_dict.get('total_tokens')}")
        
        return ExtractPortCodesResponse(
            results=[PortCodeResult(**r) for r in results],
            metering=metering
        )
    except Exception as e:
        logger.exception("extract-port-codes failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


class ExtractSchemaResponse(BaseModel):
    """Response model for /extract-schema with results and metering."""
    success: bool = True
    data: Dict[str, Any]
    metering: Optional[MeteringInfo] = None

@app.post("/extract-schema", response_model=ExtractSchemaResponse)
async def extract_schema(input_data: EmailInput):
    logger.info("Received request to extract schema for message_id: %s", input_data.email_data.message_id)
    
    try:
        message = input_data.email_data.latest_message
        
        # Validate message is not empty
        if not message or len(message.strip()) < 10:
            logger.warning("Message too short or empty for message_id: %s", input_data.email_data.message_id)
            raise HTTPException(status_code=400, detail="Email message is too short or empty")
        
        # Determine the appropriate schema
        message_type, usage_determine = await determine_schema(message)
        
        # Find the matching schema
        selected_schema = next((s for s in SCHEMAS if s["message_type"].lower() == message_type), None)
        if not selected_schema:
            logger.error("Schema not found for message_type: %s", message_type)
            # Use the first schema as fallback
            selected_schema = SCHEMAS[0]
            message_type = selected_schema["message_type"]
        
        # Extract fields based on the selected schema
        extracted_data, usage_extract = await extract_schema_fields(message, selected_schema)
        
        # Ensure message_type is set correctly
        extracted_data["message_type"] = message_type
        
        # Combine usage metadata
        combined_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for u in [usage_determine, usage_extract]:
            if u:
                combined_usage["prompt_tokens"] += u.get("prompt_tokens", 0)
                combined_usage["completion_tokens"] += u.get("completion_tokens", 0)
                combined_usage["total_tokens"] += u.get("total_tokens", 0)
        
        # Extract metering
        metering_dict = extract_metering_from_provider_response(
            combined_usage,
            provider="together-ai",
            model="meta-llama/Llama-3.3-70B-Instruct-Turbo"
        )
        metering = MeteringInfo(**metering_dict)
        logger.info(f"📊 Extract schema metering - prompt: {metering_dict.get('prompt_tokens')}, completion: {metering_dict.get('completion_tokens')}, total: {metering_dict.get('total_tokens')}")

        logger.info("Successfully extracted schema for message_id: %s with type: %s", 
                   input_data.email_data.message_id, message_type)
        
        return ExtractSchemaResponse(
            data=_make_serializable(extracted_data),
            metering=metering
        )
    
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error("Unexpected error processing request: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}") 

class ImageExtractionRequest(BaseModel):
    """Request model for image extraction endpoint using URL"""
    imageUrl: str = Field(..., description="S3 URL or HTTP URL of the image to extract")


class ImageExtractionKeyRequest(BaseModel):
    """Request model for extraction via S3 keys"""
    s3Key: Optional[str] = Field(None, description="Single S3 object key")
    s3Keys: Optional[List[str]] = Field(None, description="Multiple S3 object keys")
    bucket: Optional[str] = Field(None, description="Optional bucket override")


class ImageExtractionResponse(BaseModel):
    """Response model for image extraction endpoint"""
    success: bool
    image_url: Optional[str] = None
    s3_key: Optional[str] = None
    filename: Optional[str] = None
    extraction_method: Optional[str] = None
    extracted_data: Optional[dict] = None
    execution_time_ms: Optional[int] = None
    error: Optional[str] = None


class UploadedImageInfo(BaseModel):
    bucket: str
    key: str
    url: Optional[str] = None
    filename: Optional[str] = None


class ImageUploadResponse(BaseModel):
    """Response model for image upload endpoint"""
    success: bool
    uploaded_images: List[UploadedImageInfo]
    error: Optional[str] = None


class ImageExtractionCombinedResponse(BaseModel):
    """Response model for combined upload and extraction endpoint"""
    success: bool
    bucket: Optional[str] = None
    s3_key: Optional[str] = None
    s3_url: Optional[str] = None
    uploaded_images: List[UploadedImageInfo] = []
    filenames: List[str] = []
    extraction_method: Optional[str] = None
    extracted_data: Optional[dict] = None
    execution_time_ms: Optional[int] = None
    error: Optional[str] = None
    metering: Optional[MeteringInfo] = None



@app.post("/imageExtraction", response_model=ImageExtractionCombinedResponse)
async def image_extraction(files: List[UploadFile] = File(...), bucket: Optional[str] = None):
    """
    Upload one or more images to S3 and extract information from all of them, merging the results.
    Useful when front/back images contain different portions of the required data.
    """
    import time
    total_start = time.time()
    
    logger.info("Received request to /imageExtraction endpoint")
    if not files or len(files) == 0:
        raise HTTPException(status_code=400, detail="At least one file must be provided")

    try:
        agent = get_image_extraction_agent()
        uploaded_images: List[UploadedImageInfo] = []
        file_entries: List[Dict[str, Any]] = []

        for upload in files:
            logger.info(f"Processing file: {upload.filename} ({upload.content_type})")
            
            read_start = time.time()
            file_bytes = await upload.read()
            logger.info(f"⏱️ File read took: {(time.time() - read_start)*1000:.0f}ms")
            
            if not file_bytes:
                raise HTTPException(status_code=400, detail=f"Uploaded file {upload.filename} is empty")

            logger.info("Uploading image to S3...")
            s3_start = time.time()
            upload_result = upload_image_to_s3(
                file_bytes=file_bytes,
                filename=upload.filename,
                content_type=upload.content_type,
                bucket=bucket,
            )
            logger.info(f"⏱️ S3 upload took: {(time.time() - s3_start)*1000:.0f}ms")

            uploaded_images.append(
                UploadedImageInfo(
                    bucket=upload_result["bucket"],
                    key=upload_result["key"],
                    url=upload_result.get("url"),
                    filename=upload.filename,
                )
            )

            file_entries.append(
                {
                    "file_bytes": file_bytes,
                    "mime_type": upload.content_type,
                    "filename": upload.filename,
                    "source": "upload",
                    "source_reference": upload_result["key"],
                }
            )

        # Step 3: Extract information from the uploaded images (combined)
        logger.info("Extracting information from uploaded images...")
        extraction_start = time.time()
        
        if len(file_entries) == 1:
            entry = file_entries[0]
            extraction_result = await agent.extract_from_file_bytes(
                image_bytes=entry["file_bytes"],
                filename=entry["filename"],
                mime_type=entry.get("mime_type"),
            )
        else:
            extraction_result = await agent.extract_from_multiple_files(file_entries)
        
        extraction_time = (time.time() - extraction_start) * 1000
        logger.info(f"⏱️ Extraction took: {extraction_time:.0f}ms")
        logger.info(f"⏱️ TOTAL REQUEST TIME: {(time.time() - total_start)*1000:.0f}ms")

        if not extraction_result.get("success", False):
            logger.error(f"Image extraction failed: {extraction_result.get('error', 'Unknown error')}")
            return ImageExtractionCombinedResponse(
                success=False,
                bucket=uploaded_images[0].bucket if uploaded_images else None,
                s3_key=uploaded_images[0].key if uploaded_images else None,
                s3_url=uploaded_images[0].url if uploaded_images else None,
                uploaded_images=uploaded_images,
                error=f"Upload successful but extraction failed: {extraction_result.get('error', 'Unknown error')}",
            )

        logger.info(
            f"Successfully extracted information using {extraction_result.get('extraction_method', 'unknown')} method"
        )
        
        # Extract usage metadata if available
        usage_metadata = extraction_result.get("usage_metadata")
        logger.debug(f"📊 Image extraction - usage_metadata type: {type(usage_metadata)}, value: {usage_metadata}")
        
        # Get model name from environment (same as image extraction uses)
        model_name = os.getenv("IMAGE_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.0-flash"))
        
        # Extract metering from usage metadata
        metering_dict = extract_metering_from_provider_response(
            usage_metadata,
            provider="google",
            model=model_name
        )
        logger.info(f"📊 Image extraction metering - prompt: {metering_dict.get('prompt_tokens')}, completion: {metering_dict.get('completion_tokens')}, total: {metering_dict.get('total_tokens')}")
        metering = MeteringInfo(**metering_dict)
        
        # Remove usage_metadata from extraction_result to prevent JSON serialization errors
        if "usage_metadata" in extraction_result:
            del extraction_result["usage_metadata"]

        return ImageExtractionCombinedResponse(
            success=True,
            bucket=uploaded_images[0].bucket if uploaded_images else None,
            s3_key=uploaded_images[0].key if uploaded_images else None,
            s3_url=uploaded_images[0].url if uploaded_images else None,
            uploaded_images=uploaded_images,
            filenames=[info.filename for info in uploaded_images if info.filename],
            extraction_method=extraction_result.get("extraction_method"),
            extracted_data=_make_serializable(extraction_result.get("extracted_data", {})),
            execution_time_ms=extraction_result.get("execution_time_ms"),
            metering=metering,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in imageExtraction endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")


@app.post("/imageExtraction-test", response_model=ImageExtractionCombinedResponse)
async def image_extraction_test(files: List[UploadFile] = File(...)):
    """
    Testing-only: extract from uploaded images without uploading to S3.

    Same merge behavior as /imageExtraction (single vs multi-image), but skips S3 to avoid
    serial upload latency. Not for production persistence — use /imageExtraction when you
    need objects stored in S3.
    """
    import time

    total_start = time.time()
    logger.info("Received request to /imageExtraction-test (no S3)")

    if not files:
        raise HTTPException(status_code=400, detail="At least one file must be provided")

    async def _read_upload(upload: UploadFile) -> Tuple[Optional[str], Optional[str], bytes]:
        data = await upload.read()
        return upload.filename, upload.content_type, data

    try:
        read_results = await asyncio.gather(*[_read_upload(u) for u in files])
    except Exception as e:
        logger.error(f"Failed reading uploads: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded files: {str(e)}")

    file_entries: List[Dict[str, Any]] = []
    filenames: List[str] = []

    for filename, content_type, file_bytes in read_results:
        logger.info(f"Processing file (no S3): {filename} ({content_type})")
        if not file_bytes:
            raise HTTPException(status_code=400, detail=f"Uploaded file {filename} is empty")
        filenames.append(filename or "image")
        file_entries.append(
            {
                "file_bytes": file_bytes,
                "mime_type": content_type,
                "filename": filename or "uploaded_image",
                "source": "upload_test",
                "source_reference": filename or "uploaded_image",
            }
        )

    try:
        agent = get_image_extraction_agent()
        extraction_start = time.time()

        if len(file_entries) == 1:
            entry = file_entries[0]
            extraction_result = await agent.extract_from_file_bytes(
                image_bytes=entry["file_bytes"],
                filename=entry["filename"],
                mime_type=entry.get("mime_type"),
            )
        else:
            extraction_result = await agent.extract_from_multiple_files(file_entries)

        logger.info(
            f"⏱️ Extraction (no-S3 test) took: {(time.time() - extraction_start) * 1000:.0f}ms; "
            f"TOTAL: {(time.time() - total_start) * 1000:.0f}ms"
        )

        if not extraction_result.get("success", False):
            logger.error(f"Image extraction failed: {extraction_result.get('error', 'Unknown error')}")
            return ImageExtractionCombinedResponse(
                success=False,
                bucket=None,
                s3_key=None,
                s3_url=None,
                uploaded_images=[],
                filenames=filenames,
                error=f"Extraction failed: {extraction_result.get('error', 'Unknown error')}",
            )

        usage_metadata = extraction_result.get("usage_metadata")
        model_name = os.getenv("IMAGE_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.0-flash"))
        metering_dict = extract_metering_from_provider_response(
            usage_metadata,
            provider="google",
            model=model_name,
        )
        metering = MeteringInfo(**metering_dict)

        if "usage_metadata" in extraction_result:
            del extraction_result["usage_metadata"]

        return ImageExtractionCombinedResponse(
            success=True,
            bucket=None,
            s3_key=None,
            s3_url=None,
            uploaded_images=[],
            filenames=filenames,
            extraction_method=extraction_result.get("extraction_method"),
            extracted_data=_make_serializable(extraction_result.get("extracted_data", {})),
            execution_time_ms=extraction_result.get("execution_time_ms"),
            metering=metering,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in imageExtraction-test: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")


# New endpoint for raw vCard/JSON input
class VCardExtractionRequest(BaseModel):
    """Request model for raw vCard/text extraction"""
    vcardText: str = Field(..., description="Raw vCard text or scanned data")


@app.post("/vcard-extraction", response_model=ImageExtractionCombinedResponse)
async def extract_from_vcard(request: VCardExtractionRequest):
    """
    Process raw vCard (scanned data) directly without uploading an image.
    """
    logger.info("Received request to /vcard-extraction endpoint")

    if not request.vcardText or not request.vcardText.strip():
        raise HTTPException(status_code=400, detail="vcardText cannot be empty")

    agent = get_image_extraction_agent()
    result = agent.extract_from_vcard_text(request.vcardText)

    if not result.get("success", False):
        logger.error(f"vCard extraction failed: {result.get('error', 'Unknown error')}")
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to process vCard data"))

    # Extract metering
    usage_metadata = result.get("usage_metadata")
    model_name = os.getenv("IMAGE_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.0-flash"))
    
    metering_dict = extract_metering_from_provider_response(
        usage_metadata,
        provider="google",
        model=model_name
    )
    metering = MeteringInfo(**metering_dict)
    logger.info(f"📊 vCard extraction metering - prompt: {metering_dict.get('prompt_tokens')}, completion: {metering_dict.get('completion_tokens')}, total: {metering_dict.get('total_tokens')}")

    return ImageExtractionCombinedResponse(
        success=True,
        extraction_method=result.get("extraction_method"),
        extracted_data=_make_serializable(result.get("extracted_data")),
        filenames=[],
        uploaded_images=[],
        metering=metering
    )


@app.post("/extract-image-key", response_model=ImageExtractionCombinedResponse)
async def extract_image_from_key(request: ImageExtractionKeyRequest):
    """
    Extract information from one or more images stored in S3 by providing their object keys.
    """
    logger.info("Received request to /extract-image-key endpoint")

    keys: List[str] = []
    if request.s3Key:
        keys.append(request.s3Key)
    if request.s3Keys:
        keys.extend([k for k in request.s3Keys if k])

    if not keys:
        raise HTTPException(status_code=400, detail="Provide at least one s3Key in the request")

    try:
        agent = get_image_extraction_agent()
        downloaded_images: List[UploadedImageInfo] = []
        file_entries: List[Dict[str, Any]] = []

        for key in keys:
            logger.info(f"Downloading s3 object: {key}")
            s3_object = download_s3_object(
                key=key,
                bucket=request.bucket,
                use_env_fallback=True,
            )

            file_entries.append(
                {
                    "file_bytes": s3_object["bytes"],
                    "mime_type": s3_object.get("content_type"),
                    "filename": s3_object.get("filename"),
                    "source": "s3",
                    "source_reference": key,
                }
            )

            downloaded_images.append(
                UploadedImageInfo(
                    bucket=s3_object.get("bucket", request.bucket or ""),
                    key=key,
                    url=None,
                    filename=s3_object.get("filename"),
                )
            )

        if len(file_entries) == 1:
            entry = file_entries[0]
            extraction_result = await agent.extract_from_file_bytes(
                image_bytes=entry["file_bytes"],
                filename=entry["filename"],
                mime_type=entry.get("mime_type"),
            )
        else:
            extraction_result = await agent.extract_from_multiple_files(file_entries)

        if not extraction_result.get("success", False):
            logger.error(f"Image extraction failed: {extraction_result.get('error', 'Unknown error')}")
            raise HTTPException(
                status_code=500,
                detail=extraction_result.get("error", "Failed to extract information from image"),
            )

        logger.info(
            f"Successfully extracted information using {extraction_result.get('extraction_method', 'unknown')} method"
        )

        # Extract metering
        usage_metadata = extraction_result.get("usage_metadata")
        model_name = os.getenv("IMAGE_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.0-flash"))
        
        metering_dict = extract_metering_from_provider_response(
            usage_metadata,
            provider="google",
            model=model_name
        )
        metering = MeteringInfo(**metering_dict)
        logger.info(f"📊 Image extraction from key metering - prompt: {metering_dict.get('prompt_tokens')}, completion: {metering_dict.get('completion_tokens')}, total: {metering_dict.get('total_tokens')}")

        return ImageExtractionCombinedResponse(
            success=True,
            bucket=downloaded_images[0].bucket if downloaded_images else None,
            s3_key=downloaded_images[0].key if downloaded_images else None,
            uploaded_images=downloaded_images,
            filenames=[info.filename for info in downloaded_images if info.filename],
            extraction_method=extraction_result.get("extraction_method"),
            extracted_data=_make_serializable(extraction_result.get("extracted_data", {})),
            execution_time_ms=extraction_result.get("execution_time_ms"),
            metering=metering
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in extract-image-key endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")


@app.post("/document-extractor")
async def extract_document(
    file: UploadFile = File(..., description="Freight document file (PDF, DOCX, XLSX, CSV, JSON, TXT)"),
    use_gemini_file_api: bool = True
):
    """
    Extract structured data from a freight document.
    
    **Supported Formats:**
    - PDF (recommended for freight documents)
    - DOCX, DOC
    - XLSX, XLS
    - CSV
    - JSON
    - TXT
    - Images (PNG, JPG, etc.)
    
    **Returns:**
    - Document type (MBL, HBL, MAWB, etc.)
    - Extracted data in standard JSON schema format
    - Confidence score
    - Validation errors (if any)
    
    **Example Response:**
    ```json
    {
        "success": true,
        "document_type": "MBL",
        "billOfLading": {
            "bl_type": "MBL",
            "bl_number": "...",
            "parties": {...},
            "transport": {...},
            ...
        },
        "confidence": 0.95,
        "cached": false,
        "execution_time_ms": 1234
    }
    ```
    """
    try:
        # Validate API key (using DRY helper)
        api_key = _validate_api_key()
        
        # Read file content
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File is empty"
            )
        
        # Determine MIME type
        mime_type = get_mime_type(file.filename or "document", file.content_type)
        filename = file.filename or "document"
        
        # Compute file hash for caching
        file_hash = compute_file_hash(file_bytes)
        
        # Optionally upload to Gemini File API (for PDFs, this enables caching)
        gemini_file_uri = None
        gemini_file_uploaded = False
        if use_gemini_file_api and mime_type == 'application/pdf':
            gemini_file_uri = await upload_to_gemini_file_api(
                file_bytes=file_bytes,
                mime_type=mime_type,
                filename=filename
            )
            gemini_file_uploaded = gemini_file_uri is not None
        
        # Prepare file_info dictionary
        file_info = {
            "filename": filename,
            "mime_type": mime_type,
            "file_bytes": file_bytes,
            "gemini_file_uri": gemini_file_uri,
            "file_hash": file_hash
        }
        
        # Get extractor agent
        extractor = get_extractor_agent()
        
        # Create agent task
        task = AgentTask(
            task_id=str(uuid.uuid4()),
            session_id=str(uuid.uuid4()),
            task_name="extract_document",
            task_type="extraction",
            task_data={
                "processed_s3_files": [file_info]
            }
        )
        
        # Execute extraction
        result = await extractor.execute(task)
        
        if not result.get("success", False):
            # Check if it's an API key error
            error_msg = result.get("error") or "Document extraction failed"
            if "Invalid Google Gemini API key" in error_msg or "API key" in error_msg:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail={
                        "error": "Invalid API key",
                        "message": error_msg,
                        "help": "Get a new API key from: https://makersuite.google.com/app/apikey and update your .env file"
                    }
                )
            
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "error": error_msg,
                    "message": error_msg if error_msg != "Document extraction failed" else "Document extraction failed"
                }
            )
        
        # Extract metering from usage metadata
        usage_metadata = result.get("usage_metadata")
        model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.0-flash"))
        
        metering = extract_metering_from_provider_response(
            usage_metadata,
            provider="google",
            model=model_name
        )
        logger.info(f"📊 Document extraction metering - prompt: {metering.get('prompt_tokens')}, completion: {metering.get('completion_tokens')}, total: {metering.get('total_tokens')}")

        # Prepare response
        response_data = {
            "success": True,
            **result.get("data", {}),
            "execution_time_ms": result.get("execution_time_ms", 0),
            "metering": metering
        }
        
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=_make_serializable(response_data)
        )
        
    except HTTPException:
        raise
    except ValueError as e:
        # Handle API key validation errors
        error_str = str(e)
        if "Invalid Google Gemini API key" in error_str or "API key" in error_str:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={
                    "error": "Invalid API key",
                    "message": "The Google Gemini API key is invalid or expired. Please get a new API key from https://makersuite.google.com/app/apikey and update your .env file.",
                    "help": "Update GOOGLE_API_KEY in .env file with a valid API key"
                }
            )
        raise
    except Exception as e:
        error_str = str(e)
        
        # Check for API key errors in exception message (using DRY helper)
        if any(keyword in error_str for keyword in ["API key not valid", "API_KEY_INVALID", "INVALID_ARGUMENT", "Invalid Google Gemini API key"]):
            raise _handle_api_key_error(error_str)
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": str(e),
                "message": "An unexpected error occurred during document extraction"
            }
        )


@app.post("/document-extractor/batch")
async def extract_documents_batch(
    files: List[UploadFile] = File(..., description="Multiple freight document files"),
    use_gemini_file_api: bool = True
):
    """
    Extract structured data from multiple freight documents in batch.
    
    **Note:** Files are processed sequentially. For parallel processing,
    use multiple requests to `/document-extractor`.
    
    **Returns:**
    Array of extraction results, one per file.
    """
    results = []
    
    for file in files:
        try:
            # Read file content
            file_bytes = await file.read()
            if not file_bytes:
                results.append({
                    "filename": file.filename or "unknown",
                    "success": False,
                    "error": "File is empty"
                })
                continue
            
            # Determine MIME type
            mime_type = get_mime_type(file.filename or "document", file.content_type)
            filename = file.filename or "document"
            
            # Compute file hash
            file_hash = compute_file_hash(file_bytes)
            
            # Optionally upload to Gemini File API
            gemini_file_uri = None
            gemini_file_uploaded = False
            if use_gemini_file_api and mime_type == 'application/pdf':
                gemini_file_uri = await upload_to_gemini_file_api(
                    file_bytes=file_bytes,
                    mime_type=mime_type,
                    filename=filename
                )
                gemini_file_uploaded = gemini_file_uri is not None
            
            # Prepare file_info
            file_info = {
                "filename": filename,
                "mime_type": mime_type,
                "file_bytes": file_bytes,
                "gemini_file_uri": gemini_file_uri,
                "file_hash": file_hash
            }
            
            # Get extractor agent
            extractor = get_extractor_agent()
            
            # Create agent task
            task = AgentTask(
                task_id=str(uuid.uuid4()),
                session_id=str(uuid.uuid4()),
                task_name="extract_document",
                task_type="extraction",
                task_data={
                    "processed_s3_files": [file_info]
                }
            )
            
            # Execute extraction
            result = await extractor.execute(task)
            
            if result.get("success", False):
                # Extract metering from usage metadata
                usage_metadata = result.get("usage_metadata")
                model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.0-flash"))
                
                curr_metering = extract_metering_from_provider_response(
                    usage_metadata,
                    provider="google",
                    model=model_name
                )
                
                results.append({
                    "filename": filename,
                    "success": True,
                    **_make_serializable(result.get("data", {})),
                    "execution_time_ms": result.get("execution_time_ms", 0),
                    "gemini_file_uploaded": gemini_file_uploaded,
                    "gemini_file_uri": gemini_file_uri if gemini_file_uploaded else None,
                    "metering": curr_metering
                })
            else:
                results.append({
                    "filename": filename,
                    "success": False,
                    "error": result.get("error", "Unknown error")
                })
                
        except Exception as e:
            results.append({
                "filename": file.filename or "unknown",
                "success": False,
                "error": str(e)
            })
    
    return {
        "success": True,
        "total_files": len(files),
        "results": results
    }


# ==================== Helper Functions ====================

def get_together_ai_model() -> str:
    """Get Together AI model name from environment or use default."""
    return os.getenv("TOGETHER_AI_MODEL", os.getenv("DEFAULT_TOGETHER_MODEL", "meta-llama/Llama-3.3-70B-Instruct-Turbo"))

def extract_metering_from_provider_response(
    provider_response: Any,
    provider: str,
    model: str
) -> Dict[str, Any]:
    """
    Extract usage metadata from provider response and format as metering object.
    
    Supports:
    - Google Gemini: response.usage_metadata.prompt_token_count, candidates_token_count, total_token_count
    - Together AI: response.usage.prompt_tokens, completion_tokens, total_tokens
    - LangChain Together: response.response_metadata.get('token_usage', {})
    
    Args:
        provider_response: The raw response object from the AI provider OR the usage_metadata object itself
        provider: Provider name (e.g., "google", "together-ai")
        model: Model identifier used
        
    Returns:
        Dictionary with metering information:
        {
            "provider": str,
            "model": str,
            "prompt_tokens": int | None,
            "completion_tokens": int | None,
            "total_tokens": int | None
        }
    """
    metering = {
        "provider": provider,
        "model": model,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None
    }
    
    # Handle None or empty input
    if not provider_response:
        logger.debug(f"⚠️ No provider_response provided for {provider}")
        return metering
    
    try:
        # Handle Google Gemini API response
        if provider.lower() in ["google", "gemini"]:
            usage = None
            
            # CRITICAL FIX: Check if provider_response is ALREADY the usage_metadata object
            # This happens when services extract and pass usage_metadata directly
            if hasattr(provider_response, 'prompt_token_count') or hasattr(provider_response, 'candidates_token_count') or hasattr(provider_response, 'total_token_count'):
                # provider_response IS the usage_metadata object itself
                usage = provider_response
                logger.debug(f"📊 provider_response IS usage_metadata object directly (type: {type(usage).__name__})")
            # Check if it's a dict with token count keys
            elif isinstance(provider_response, dict) and ('prompt_token_count' in provider_response or 'prompt_tokens' in provider_response):
                usage = provider_response
                logger.debug(f"📊 provider_response IS usage dict directly")
            # Otherwise, try to extract usage_metadata from response object
            elif hasattr(provider_response, 'usage_metadata'):
                usage = provider_response.usage_metadata
                logger.debug(f"📊 Found usage_metadata via response.usage_metadata (type: {type(usage).__name__})")
            elif hasattr(provider_response, 'usage'):
                usage = provider_response.usage
                logger.debug(f"📊 Found usage via response.usage (type: {type(usage).__name__})")
            elif isinstance(provider_response, dict):
                usage = provider_response.get('usage_metadata') or provider_response.get('usage')
                logger.debug(f"📊 Found usage in dict: {type(usage)}")
            
            # Extract token counts from usage object
            if usage:
                logger.debug(f"📊 Processing usage object type: {type(usage).__name__}")
                
                # Try different attribute names (for different library versions)
                try:
                    # New google.genai library uses: prompt_token_count, candidates_token_count, total_token_count
                    if hasattr(usage, 'prompt_token_count'):
                        metering["prompt_tokens"] = usage.prompt_token_count
                        logger.debug(f"📊 Got prompt_tokens from prompt_token_count: {usage.prompt_token_count}")
                    elif hasattr(usage, 'prompt_tokens'):
                        metering["prompt_tokens"] = usage.prompt_tokens
                        logger.debug(f"📊 Got prompt_tokens from prompt_tokens: {usage.prompt_tokens}")
                    
                    if hasattr(usage, 'candidates_token_count'):
                        metering["completion_tokens"] = usage.candidates_token_count
                        logger.debug(f"📊 Got completion_tokens from candidates_token_count: {usage.candidates_token_count}")
                    elif hasattr(usage, 'completion_tokens'):
                        metering["completion_tokens"] = usage.completion_tokens
                        logger.debug(f"📊 Got completion_tokens from completion_tokens: {usage.completion_tokens}")
                    
                    if hasattr(usage, 'total_token_count'):
                        metering["total_tokens"] = usage.total_token_count
                        logger.debug(f"📊 Got total_tokens from total_token_count: {usage.total_token_count}")
                    elif hasattr(usage, 'total_tokens'):
                        metering["total_tokens"] = usage.total_tokens
                        logger.debug(f"📊 Got total_tokens from total_tokens: {usage.total_tokens}")
                    
                    # If it's a dict-like object, try get() method as fallback
                    if isinstance(usage, dict) or (hasattr(usage, 'get') and callable(getattr(usage, 'get'))):
                        if metering["prompt_tokens"] is None:
                            metering["prompt_tokens"] = usage.get('prompt_token_count') or usage.get('prompt_tokens')
                        if metering["completion_tokens"] is None:
                            metering["completion_tokens"] = usage.get('candidates_token_count') or usage.get('completion_tokens')
                        if metering["total_tokens"] is None:
                            metering["total_tokens"] = usage.get('total_token_count') or usage.get('total_tokens')
                    
                    # Log final values
                    logger.info(f"📊 Final metering values - prompt: {metering['prompt_tokens']}, completion: {metering['completion_tokens']}, total: {metering['total_tokens']}")
                except Exception as e:
                    logger.warning(f"⚠️ Error accessing usage attributes: {e}", exc_info=True)
            else:
                logger.debug(f"⚠️ No usage_metadata found in provider_response. Type: {type(provider_response).__name__}")
        
        # Handle Together AI API response (dict format)
        elif provider.lower() in ["together-ai", "together"]:
            if isinstance(provider_response, dict):
                # Check if provider_response is already the usage dict (has prompt_tokens/completion_tokens keys)
                # OR if it's the full response with a 'usage' key
                if 'prompt_tokens' in provider_response or 'completion_tokens' in provider_response:
                    # provider_response IS the usage dict itself (e.g., from generate_email which returns usage_metadata)
                    usage = provider_response
                    logger.debug(f"📊 Together AI - provider_response IS usage dict directly (type: {type(usage).__name__})")
                else:
                    # provider_response is the full response, extract usage
                    usage = provider_response.get('usage', {})
                    logger.debug(f"📊 Together AI - extracted usage from response.usage (type: {type(usage).__name__})")
                
                if usage:
                    metering["prompt_tokens"] = usage.get('prompt_tokens')
                    metering["completion_tokens"] = usage.get('completion_tokens')
                    metering["total_tokens"] = usage.get('total_tokens')
                    logger.info(f"📊 Together AI metering - prompt: {metering['prompt_tokens']}, completion: {metering['completion_tokens']}, total: {metering['total_tokens']}")
                else:
                    logger.debug(f"⚠️ Together AI - usage dict is empty or None")
        
        # Handle LangChain Together responses
        elif provider.lower() in ["langchain-together", "langchain"]:
            if hasattr(provider_response, 'response_metadata'):
                token_usage = provider_response.response_metadata.get('token_usage', {})
                if token_usage:
                    metering["prompt_tokens"] = token_usage.get('prompt_tokens')
                    metering["completion_tokens"] = token_usage.get('completion_tokens')
                    metering["total_tokens"] = token_usage.get('total_tokens')
                    logger.info(f"📊 LangChain metering - prompt: {metering['prompt_tokens']}, completion: {metering['completion_tokens']}, total: {metering['total_tokens']}")
            elif isinstance(provider_response, dict):
                response_metadata = provider_response.get('response_metadata', {})
                token_usage = response_metadata.get('token_usage', {})
                if token_usage:
                    metering["prompt_tokens"] = token_usage.get('prompt_tokens')
                    metering["completion_tokens"] = token_usage.get('completion_tokens')
                    metering["total_tokens"] = token_usage.get('total_tokens')
                    logger.info(f"📊 LangChain (dict) metering - prompt: {metering['prompt_tokens']}, completion: {metering['completion_tokens']}, total: {metering['total_tokens']}")
    
    except Exception as e:
        logger.warning(f"Failed to extract usage metadata from {provider} response: {e}", exc_info=True)
    
    return metering

def _parse_boolean_param(value: Any, param_name: str, default: bool = True) -> bool:
    """Parse boolean parameter from string or boolean value (DRY helper)."""
    if isinstance(value, str):
        value_lower = value.lower().strip()
        if value_lower in ["true", "1", "yes", "on"]:
            return True
        elif value_lower in ["false", "0", "no", "off"]:
            return False
        else:
            logger.warning(f"Invalid {param_name} value: '{value}', defaulting to {default}")
            return default
    elif isinstance(value, bool):
        return value
    else:
        logger.warning(f"Invalid {param_name} type: {type(value)}, defaulting to {default}")
        return default

def _process_json_schema(json_schema: Optional[str]) -> Optional[bytes]:
    """Process and validate JSON schema string (DRY helper)."""
    if json_schema is None:
        logger.info("ℹ️ No JSON schema provided - will return document description/summary")
        return None
    
    try:
        json_schema = json_schema.strip() if json_schema else None
        if not json_schema:
            logger.warning("⚠️ JSON schema provided but is empty after stripping")
            return None
        
        # Validate JSON by parsing it
        try:
            parsed_schema = json.loads(json_schema)
            # Convert back to bytes for the extractor
            schema_bytes = json.dumps(parsed_schema).encode('utf-8')
            logger.info(f"✅ JSON schema parsed successfully ({len(schema_bytes)} bytes)")
            return schema_bytes
        except json.JSONDecodeError as e:
            logger.error(f"❌ Invalid JSON schema format: {e}")
            logger.error(f"JSON schema preview (first 200 chars): {json_schema[:200]}...")
            return None
    except Exception as e:
        logger.error(f"❌ Failed to process JSON schema: {e}", exc_info=True)
        return None

def _validate_api_key() -> str:
    """Validate and return API key (DRY helper)."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "API key not configured",
                "message": "Please set GOOGLE_API_KEY in .env file or environment variables. Get your API key from: https://makersuite.google.com/app/apikey"
            }
        )
    return api_key.strip()

def _handle_api_key_error(error_str: str) -> HTTPException:
    """Create standardized API key error response (DRY helper)."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={
            "error": "Invalid API key",
            "message": "The Google Gemini API key is invalid or expired. Please get a new API key from https://makersuite.google.com/app/apikey and update your .env file.",
            "help": "Update GOOGLE_API_KEY in .env file with a valid API key"
        }
    )

def _strip_html_tags(html_content: str) -> str:
    """
    Strip HTML tags from content and convert to plain text.

    Args:
        html_content: HTML string

    Returns:
        Plain text with HTML tags removed
    """
    if not html_content:
        return ""

    # Remove script and style elements
    text = re.sub(r'<script[^>]*>.*?</script>', '', html_content, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL | re.IGNORECASE)

    # Replace common block elements with newlines
    text = re.sub(r'<br\s*/?>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'</?(?:div|p|tr|li|h[1-6])[^>]*>', '\n', text, flags=re.IGNORECASE)

    # Remove all remaining HTML tags
    text = re.sub(r'<[^>]+>', '', text)

    # Decode HTML entities
    text = html_unescape(text)

    # Clean up whitespace
    text = re.sub(r'\n\s*\n', '\n\n', text)  # Multiple newlines to double newline
    text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces to single space
    text = text.strip()

    return text
    
def _extract_signature_block_from_html(html_content: str) -> Dict[str, Any]:
    """
    Extract the signature portion from HTML content.
    
    Args:
        html_content: HTML string
        
    Returns:
        Dict containing signature text and metadata
    """
    if not html_content:
        return {"text": "", "has_cid_images": False}
        
    # Split at common salutations (case-insensitive)
    salutations = [
        r'Regards', r'Best regards', r'Thanks & Regards', r'Thanks and Regards', 
        r'Sincerely', r'Warm regards', r'Best', r'Thanks', r'Thank you'
    ]
    pattern = r'(' + '|'.join(salutations) + r')'
    
    # Find all matches of salutations
    matches = list(re.finditer(pattern, html_content, flags=re.IGNORECASE))
    
    signature_html = html_content
    if matches:
        # Take everything from the last salutation match
        last_match = matches[-1]
        signature_html = html_content[last_match.start():]
        
    # Strip HTML to get clean text
    signature_text = _strip_html_tags(signature_html)
    
    # Check for CID references
    has_cid_images = bool(re.search(r'src="cid:', signature_html, re.IGNORECASE))
    
    return {
        "text": signature_text,
        "has_cid_images": has_cid_images
    }

def _format_email_thread_for_extraction(email_thread_data: Dict[str, Any]) -> str:
    """
    Format email thread JSON into structured text for LLM extraction.

    Args:
        email_thread_data: Email thread dictionary with 'emails' array and optional metadata

    Returns:
        Formatted text representation of the email thread

    Raises:
        ValueError: If email_thread_data is invalid or missing required fields
    """
    if not isinstance(email_thread_data, dict):
        raise ValueError("email_thread must be a JSON object")

    emails = email_thread_data.get("emails", [])
    if not emails:
        raise ValueError("email_thread must contain 'emails' array with at least one email")

    if not isinstance(emails, list):
        raise ValueError("'emails' must be an array")

    # Build formatted output
    lines = ["=== EMAIL THREAD ===", ""]

    # Add thread metadata if available
    if email_thread_data.get("transport_type"):
        lines.append(f"Transport Type: {email_thread_data['transport_type']}")
    if email_thread_data.get("transport_mode"):
        lines.append(f"Transport Mode: {email_thread_data['transport_mode']}")
    if email_thread_data.get("thread_id"):
        lines.append(f"Thread ID: {email_thread_data['thread_id']}")

    if len(lines) > 2:  # If we added any metadata
        lines.append("")

    lines.append(f"Total Emails: {len(emails)}")
    lines.append("")

    # Sort emails by date (oldest first) for chronological order
    sorted_emails = sorted(
        emails,
        key=lambda e: e.get("email_date", ""),
        reverse=False  # Oldest first
    )

    # Format each email
    for idx, email in enumerate(sorted_emails, 1):
        lines.append(f"--- Email {idx} of {len(sorted_emails)} ---")

        # Sender
        sender = email.get("sender", {})
        if isinstance(sender, dict):
            sender_name = sender.get("name", "")
            sender_email = sender.get("email", "")
            if sender_name and sender_email:
                lines.append(f"From: {sender_name} <{sender_email}>")
            elif sender_email:
                lines.append(f"From: {sender_email}")
            elif sender_name:
                lines.append(f"From: {sender_name}")
        elif isinstance(sender, str):
            lines.append(f"From: {sender}")

        # Recipients
        recipients = email.get("recipients", {})
        if isinstance(recipients, dict):
            to_list = recipients.get("to", [])
            if to_list:
                to_formatted = []
                for r in to_list:
                    if isinstance(r, dict):
                        r_name = r.get("name", "")
                        r_email = r.get("email", "")
                        if r_name and r_email:
                            to_formatted.append(f"{r_name} <{r_email}>")
                        elif r_email:
                            to_formatted.append(r_email)
                    elif isinstance(r, str):
                        to_formatted.append(r)
                if to_formatted:
                    lines.append(f"To: {', '.join(to_formatted)}")

            cc_list = recipients.get("cc", [])
            if cc_list:
                cc_formatted = []
                for r in cc_list:
                    if isinstance(r, dict):
                        r_name = r.get("name", "")
                        r_email = r.get("email", "")
                        if r_name and r_email:
                            cc_formatted.append(f"{r_name} <{r_email}>")
                        elif r_email:
                            cc_formatted.append(r_email)
                    elif isinstance(r, str):
                        cc_formatted.append(r)
                if cc_formatted:
                    lines.append(f"CC: {', '.join(cc_formatted)}")

        # Date
        if email.get("email_date"):
            lines.append(f"Date: {email['email_date']}")

        # Subject
        if email.get("email_subject"):
            lines.append(f"Subject: {email['email_subject']}")

        # Message ID (for reference)
        if email.get("message_id"):
            lines.append(f"Message-ID: {email['message_id']}")

        lines.append("")  # Blank line before content

        # Email body - use html_content and strip HTML tags
        html_content = email.get("html_content", "")
        if html_content:
            plain_text = _strip_html_tags(html_content)
            if plain_text:
                lines.append("Content:")
                lines.append(plain_text)
            else:
                lines.append("Content: [Empty]")
        else:
            # Fallback to latest_message if no html_content
            latest_message = email.get("latest_message", "")
            if latest_message:
                lines.append("Content:")
                lines.append(latest_message)
            else:
                lines.append("Content: [Empty]")

        # Attachments info
        attachments = email.get("attachments", [])
        if attachments:
            lines.append("")
            lines.append(f"Attachments ({len(attachments)}):")
            for att in attachments:
                if isinstance(att, dict):
                    att_name = att.get("filename") or att.get("name") or "Unknown"
                    lines.append(f"  - {att_name}")
                elif isinstance(att, str):
                    lines.append(f"  - {att}")

        lines.append("")  # Blank line between emails

    lines.append("=== END OF EMAIL THREAD ===")

    return "\n".join(lines)

# ==================== API Response Helpers ====================

def create_success_response(
    data: Any,
    message: str = "Operation completed successfully",
    metadata: Optional[Dict[str, Any]] = None,
    status_code: int = 200,
    metering: Optional[Dict[str, Any]] = None
) -> JSONResponse:
    """
    Create a standardized success response.
    
    Args:
        data: The main response data
        message: Success message
        metadata: Optional metadata (record count, processing time, etc.)
        status_code: HTTP status code (default: 200)
        metering: Optional metering information
    
    Returns:
        JSONResponse with standardized format
    """
    response_body = {
        "success": True,
        "status_code": status_code,
        "message": message,
        "data": _make_serializable(data)
    }
    
    if metadata:
        response_body["metadata"] = metadata
    
    if metering:
        response_body["metering"] = metering
    
    response_body["timestamp"] = datetime.utcnow().isoformat() + "Z"
    
    return JSONResponse(
        status_code=status_code,
        content=response_body
    )


def create_error_response(
    error_type: str,
    message: str,
    status_code: int,
    help_text: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None
) -> HTTPException:
    """
    Create a standardized error response.
    
    Args:
        error_type: Type of error (e.g., "Invalid Input", "Rate Limit")
        message: Human-readable error message
        status_code: HTTP status code
        help_text: Optional help text for resolving the error
        details: Optional additional error details
    
    Returns:
        HTTPException with standardized format
    """
    error_body = {
        "success": False,
        "status_code": status_code,
        "error": error_type,
        "message": message,
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }
    
    if help_text:
        error_body["help"] = help_text
    
    if details:
        error_body["details"] = details
    
    return HTTPException(
        status_code=status_code,
        detail=error_body
    )


def extract_message_from_http_exception(e: HTTPException) -> str:
    """
    Extract message from HTTPException detail.
    
    Args:
        e: HTTPException instance
        
    Returns:
        Extracted message string
    """
    if isinstance(e.detail, dict):
        return e.detail.get("message", str(e.detail))
    elif isinstance(e.detail, str):
        return e.detail
    else:
        return str(e.detail) if e.detail else "An error occurred"


# ==================== Generic Document Extractor Endpoint ====================

@app.post("/generic-document-extractor")
async def generic_document_extractor(
    document: Optional[UploadFile] = File(None, description="Document file (PDF, DOCX, XLSX, CSV, JSON, TXT, images) - OPTIONAL if S3 details provided"),
    instructions: Optional[str] = Form(None, description="Instructions text (markdown/text string with extraction instructions) - OPTIONAL"),
    json_schema: Optional[str] = Form(None, description="JSON Schema as text string (defines the expected output structure) - OPTIONAL"),
    use_gemini_file_api: str = Form("true", description="Whether to upload to Gemini File API (true/false as string)"),
    s3_key: Optional[str] = Form(None, description="S3 object key - OPTIONAL (priority over document file)"),
    s3_url: Optional[str] = Form(None, description="S3 URL or HTTP URL - OPTIONAL (priority over document file)"),
    bucket: Optional[str] = Form(None, description="S3 bucket name - REQUIRED if s3_key is provided"),
    aws_region: Optional[str] = Form(None, description="AWS region - REQUIRED if s3_key is provided (not from env vars)"),
    aws_access_key_id: Optional[str] = Form(None, description="AWS access key ID - REQUIRED if s3_key is provided (not from env vars)"),
    aws_secret_access_key: Optional[str] = Form(None, description="AWS secret access key - REQUIRED if s3_key is provided (not from env vars)"),
    extraction_id: Optional[str] = Form(None, description="Extraction ID - unique identifier for this extraction request"),
    user_id: Optional[str] = Form(None, description="User ID - identifier for the user making the request"),
    orchestration: Optional[str] = Form(None, description="Orchestration type - 'aws' for Step Functions, 'kafka' for Kafka (currently only 'aws' is supported)"),
    step_function_arn: Optional[str] = Form(None, description="AWS Step Functions State Machine ARN - REQUIRED if orchestration='aws'"),
    retry_count: Optional[int] = Form(None, description="Retry count for this extraction request"),
    schema_name: Optional[str] = Form(None, description="Schema name for the document type"),
    context_json: Optional[str] = Form(None, description="Context JSON with account/workspace/control unit metadata")
):
    """
    Generic Document Extractor - Production Ready

    Extract structured data from ANY document type using:
    1. Document file OR S3 details (S3 has priority)
    2. Instructions string (text/markdown string with extraction instructions)
    3. JSON Schema file (defines the expected output structure)

    **This endpoint works with ANY document type, not just freight documents.**

    **New Parameters:**
    - extraction_id: Unique identifier for this extraction request (optional)
    - user_id: Identifier for the user making the request (optional)
    - orchestration: Orchestration type - 'aws' to trigger Step Functions state machine, 'kafka' for Kafka (optional, currently only 'aws' is supported)

    **Orchestration:**
    - If orchestration='aws' is provided, the extraction will be triggered via AWS Step Functions
    - The Step Functions ARN should be set in environment variable: STEP_FUNCTIONS_STATE_MACHINE_ARN
    - If orchestration is not provided or is None, extraction runs synchronously (default behavior)

    **Document Source Priority:**
    1. S3 Key (s3_key parameter) - Highest priority
    2. S3/HTTP URL (s3_url parameter) - Second priority
    3. Document file upload (document parameter) - Fallback

    **At least one document source must be provided (S3 details OR document file).**
    
    **AWS S3 Configuration (from request payload only, NOT from environment variables):**
    - bucket: S3 bucket name (REQUIRED if s3_key is provided)
    - aws_region: AWS region (optional, but recommended if s3_key is provided)
    - aws_access_key_id: AWS access key ID (optional, but if provided, aws_secret_access_key must also be provided)
    - aws_secret_access_key: AWS secret access key (optional, but if provided, aws_access_key_id must also be provided)
    
    **Important Notes:**
    - All S3 parameters (bucket, aws_region, aws_access_key_id, aws_secret_access_key) must come from the request payload
    - Environment variables (.env file) are NOT used for these parameters
    - If both aws_access_key_id and aws_secret_access_key are provided, they will be used for authentication
    - If neither credential is provided, default AWS credentials (IAM role, instance profile, etc.) will be used
    - If only one credential is provided, an error will be returned
    
    **Supported Document Formats:**
    - PDF (recommended for best quality)
    - DOCX, DOC
    - XLSX, XLS
    - CSV
    - JSON
    - TXT
    - Images (PNG, JPG, etc.)
    
    **Instructions Parameter:**
    - Text or markdown string
    - Contains instructions on how to extract data from the document
    - Should describe what fields to extract and any special rules
    - Can be passed as a string in form-data or JSON body
    
    **JSON Schema Parameter:**
    - Valid JSON Schema as text string
    - Defines the structure of the output JSON
    - Should follow JSON Schema draft-07 specification
    - Pass as a JSON string in form-data (not a file)
    
    **Returns:**
    - Extracted data in the structure defined by the JSON schema
    - Confidence score
    - Validation errors (if any)
    
    **Example Request (form-data with file):**
    ```bash
    curl -X POST "http://localhost:8000/generic-document-extractor" \\
      -F "document=@invoice.pdf" \\
      -F "instructions=Extract invoice number, date, vendor name, and total amount" \\
      -F 'json_schema={"type":"object","properties":{"invoice_number":{"type":"string"},"date":{"type":"string"},"vendor":{"type":"string"},"total":{"type":"number"}}}'
    ```
    
    **Example Request (form-data with S3 key):**
    ```bash
    curl -X POST "http://localhost:8000/generic-document-extractor" \\
      -F "s3_key=uploads/2024/01/15/abc123_invoice.pdf" \\
      -F "bucket=my-documents-bucket" \\
      -F "aws_region=us-east-1" \\
      -F "aws_access_key_id=AKIAIOSFODNN7EXAMPLE" \\
      -F "aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY" \\
      -F "instructions=Extract invoice number, date, vendor name, and total amount" \\
      -F 'json_schema={"type":"object","properties":{"invoice_number":{"type":"string"},"date":{"type":"string"},"vendor":{"type":"string"},"total":{"type":"number"}}}'
    ```
    
    **Example Request (form-data with S3 URL):**
    ```bash
    curl -X POST "http://localhost:8000/generic-document-extractor" \\
      -F "s3_url=https://my-bucket.s3.amazonaws.com/uploads/invoice.pdf" \\
      -F "instructions=Extract invoice number, date, vendor name, and total amount" \\
      -F 'json_schema={"type":"object","properties":{"invoice_number":{"type":"string"},"date":{"type":"string"},"vendor":{"type":"string"},"total":{"type":"number"}}}'
    ```
    
    **Performance Tuning (Environment Variables):**
    - `GEMINI_MAX_CONCURRENT`: Max parallel API calls (default: auto, recommended: 15-20 for large files)
    - `DOCUMENT_EXTRACTION_MODEL`: Model to use (default: gemini-2.5-pro, alternative: gemini-2.0-flash for speed)
    - `FREIGHT_EXTRACTOR_MAX_RETRIES`: Max retries per chunk (default: 1)
    - `FREIGHT_EXTRACTOR_RETRY_DELAY`: Retry delay in seconds (default: 0.3)
    - `GEMINI_FILE_PROCESSING_TIMEOUT`: Max seconds to wait for Gemini File API processing (default: 300). If exceeded, extraction falls back to inline bytes.
    - `GEMINI_API_TIMEOUT`: Max seconds to wait for Gemini API response (default: 300 = 5 minutes). Prevents infinite hangs on slow/stuck API calls.
    - Pass `use_gemini_file_api=false` in the request to skip File API and use inline bytes only (avoids upload/poll; can help with timeouts).
    
    **Example for maximum speed:**
    ```bash
    export GEMINI_MAX_CONCURRENT=20
    export DOCUMENT_EXTRACTION_MODEL=gemini-2.5-pro
    ```
    """
    # Variables to track status and message for Step Functions
    step_functions_status_code = 200
    step_functions_message = "Document extraction completed successfully"
    extraction_result = None
    step_functions_status = None
    usage_metadata = None
    step_functions_metering = None
    document_filename = None
    document_mime_type = None
    extractor = None
    
    try:
        # ========== 1. Request & Input Basics ==========
        
        # Validate API key (using DRY helper)
        api_key = _validate_api_key()
        
        logger.info(
            f"📥 /generic-document-extractor request — "
            f"extraction_id={extraction_id}, user_id={user_id}, "
            f"s3_key={s3_key}, bucket={bucket}, aws_region={aws_region}, "
            f"schema_name={schema_name}, retry_count={retry_count}, "
            f"orchestration={orchestration}, step_function_arn={step_function_arn}, "
            f"has_document={'yes' if document else 'no'}, s3_url={s3_url}, "
            f"has_json_schema={'yes' if json_schema else 'no'}, has_instructions={'yes' if instructions else 'no'}"
        )

        # Initialize generic extractor early (needed for S3 downloads)
        try:
            extractor = GenericDocumentExtractor()
        except RuntimeError as e:
            error_msg = str(e)
            if "API key" in error_msg or "GOOGLE_API_KEY" in error_msg:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail={
                        "error": "API key not configured",
                        "message": "Please set GOOGLE_API_KEY in .env file or environment variables."
                    }
                )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "error": "Extractor initialization failed",
                    "message": str(e)
                }
            )
        
        # ========== Document Source Resolution (Priority: S3 Key > S3 URL > File Upload) ==========
        document_bytes = None
        document_filename = None
        document_mime_type = None
        
        # Priority 1: Try S3 key
        if s3_key:
            # Validate required parameters for S3 key download
            if not bucket:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": "Missing required parameter",
                        "message": "bucket is required when s3_key is provided. Parameters must come from request payload, not environment variables."
                    }
                )
            
            # Validate credentials - if one is provided, both must be provided
            if (aws_access_key_id and not aws_secret_access_key) or (aws_secret_access_key and not aws_access_key_id):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": "Invalid credentials",
                        "message": "Both aws_access_key_id and aws_secret_access_key must be provided together, or neither (to use default AWS credentials). Parameters must come from request payload, not environment variables."
                    }
                )
            
            logger.info(f"📥 Attempting to download document from S3 key: {s3_key} (bucket: {bucket}, region: {aws_region or 'not provided'})")
            try:
                document_bytes, document_mime_type, document_filename = extractor.download_document(
                    s3_key=s3_key,
                    bucket=bucket,
                    aws_region=aws_region,
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key
                )
                if document_bytes:
                    logger.info(f"✅ Successfully downloaded document from S3 key: {document_filename}")
                else:
                    logger.warning(f"⚠️ Failed to download from S3 key, will try other sources")
            except Exception as e:
                logger.warning(f"⚠️ Error downloading from S3 key: {e}, will try other sources")
        
        # Priority 2: Try S3/HTTP URL
        if not document_bytes and s3_url:
            logger.info(f"📥 Attempting to download document from URL: {s3_url}")
            try:
                document_bytes, document_mime_type, document_filename = extractor.download_document(
                    document_url=s3_url
                )
                if document_bytes:
                    logger.info(f"✅ Successfully downloaded document from URL: {document_filename}")
                else:
                    logger.warning(f"⚠️ Failed to download from URL, will try file upload")
            except Exception as e:
                logger.warning(f"⚠️ Error downloading from URL: {e}, will try file upload")
        
        # Priority 3: Fallback to file upload
        if not document_bytes:
            if document is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": "Missing required field",
                        "message": "Either document file, s3_key, or s3_url must be provided"
                    }
                )

            logger.info(f"📥 Reading document from file upload: {document.filename}")
            # Read document file
            try:
                document_bytes = await document.read()
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": "Failed to read document file",
                        "message": f"Could not read document file: {str(e)}"
                    }
                )

            # Validate document file is not empty
            if not document_bytes or len(document_bytes) == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": "Empty document file",
                        "message": "Document file is empty (0 bytes). Please provide a valid document file."
                    }
                )

            # Determine MIME type and filename from uploaded file
            document_mime_type = get_mime_type(document.filename or "document", document.content_type)
            document_filename = document.filename or "document"

        # Final validation: ensure we have document bytes
        if not document_bytes or len(document_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "No document content",
                    "message": "Could not retrieve document content from any source (S3 key, S3 URL, or file upload)."
                }
            )

        # Ensure filename and mime_type are set
        if not document_filename:
            document_filename = "document"
        if not document_mime_type:
            document_mime_type = "application/octet-stream"
        
        # Process instructions (OPTIONAL)
        instructions_text = None
        if instructions is not None:
            instructions_text = instructions.strip() if instructions else None
            if not instructions_text:
                instructions_text = None  # Treat empty string as missing
        
        # Validate use_gemini_file_api parameter (DRY: extracted to helper function)
        use_gemini_file_api_bool = _parse_boolean_param(use_gemini_file_api, "use_gemini_file_api", default=True)
        
        # If orchestration is "kafka", log that it's not yet supported
        if orchestration and orchestration.lower() == "kafka":
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail={
                    "error": "Kafka orchestration not yet implemented",
                    "message": "Kafka orchestration is planned but not yet available. Currently only 'aws' orchestration is supported."
                }
            )
        
        # Process JSON schema (OPTIONAL) - accept as text string
        schema_bytes = _process_json_schema(json_schema)

        # If content type is generic, try to infer from filename
        if document_mime_type == 'application/octet-stream' and document_filename:
            # Try to get better MIME type from extension
            inferred_type = get_mime_type(document_filename, None)
            if inferred_type != 'application/octet-stream':
                document_mime_type = inferred_type
                logger.info(f"Inferred MIME type from filename: {document_mime_type}")

        # Optionally upload to Gemini File API (for PDFs)
        gemini_file_uri = None
        if use_gemini_file_api_bool and document_mime_type == 'application/pdf':
            try:
                gemini_file_uri = await upload_to_gemini_file_api(
                    file_bytes=document_bytes,
                    mime_type=document_mime_type,
                    filename=document_filename
                )
            except Exception as e:
                logger.warning(f"Gemini File API upload failed (will use direct bytes): {e}")
                gemini_file_uri = None

        # Prepare orchestration config for incremental Step Functions hits (if enabled)
        orchestration_config = None
        if orchestration and orchestration.lower() == "aws":
            orchestration_config = {
                "orchestration": "aws",
                "step_function_arn": step_function_arn,
                "extraction_id": extraction_id,
                "user_id": user_id,
                "aws_region": aws_region,
                "aws_access_key_id": aws_access_key_id,
                "aws_secret_access_key": aws_secret_access_key,
                "user_input": {
                    "original_request": {
                        "extraction_id": extraction_id,
                        "user_id": user_id,
                        "s3_key": s3_key,
                        "bucket": bucket,
                        "aws_region": aws_region,
                        "aws_access_key_id": aws_access_key_id,
                        "aws_secret_access_key": aws_secret_access_key,
                        "retry_count": retry_count,
                        "instructions": instructions_text if 'instructions_text' in locals() else None,
                        "json_schema": json_schema,
                        "orchestration": orchestration,
                        "email_thread": None,
                        "extraction_type": None,
                        "input_source": None,
                        "is_temporary_s3_key": None,
                        "schema_name": schema_name,
                        "context_json": context_json,
                        "s3_url": s3_url,
                        "use_gemini_file_api": use_gemini_file_api_bool if 'use_gemini_file_api_bool' in locals() else True,
                        "filename": document_filename,
                        "mime_type": document_mime_type
                    }
                }
            }

        # Extract data (instructions and schema are optional)
        try:
            extraction_result = await extractor.extract(
                document_file_bytes=document_bytes,
                document_filename=document_filename,
                document_mime_type=document_mime_type,
                instructions=instructions_text,  # Can be None
                json_schema_file_bytes=schema_bytes,  # Can be None
                gemini_file_uri=gemini_file_uri,
                orchestration_config=orchestration_config
            )
        except ValueError as e:
            # User input errors (4xx)
            error_str = str(e)
            # Create HTTPException first to get the proper message
            http_exception = create_error_response(
                error_type="Invalid Input",
                message=error_str,
                status_code=400,
                help_text="Please check your input parameters and try again"
            )
            # Extract message from the exception
            step_functions_status_code = http_exception.status_code
            step_functions_message = extract_message_from_http_exception(http_exception)
            raise http_exception
        except RuntimeError as e:
            # System/LLM errors (5xx)
            error_str = str(e)
            error_lower = error_str.lower()
            logger.error(f"Extraction failed: {error_str}", exc_info=True)
            
            # Provide more specific error messages based on error type
            http_exception = None
            if "api key" in error_lower or "invalid" in error_lower and "key" in error_lower:
                http_exception = create_error_response(
                    error_type="Invalid API Key",
                    message="The Google Gemini API key is invalid or expired",
                    status_code=401,
                    help_text="Update GOOGLE_API_KEY in .env file with a valid API key from https://makersuite.google.com/app/apikey"
                )
            elif "rate limit" in error_lower or "429" in error_str or "quota" in error_lower:
                http_exception = create_error_response(
                    error_type="Rate Limit Exceeded",
                    message="API rate limit exceeded. Please wait a moment and try again",
                    status_code=429,
                    help_text="Consider upgrading your API tier or reducing request frequency"
                )
            elif "truncated" in error_lower or "delimiter" in error_lower or "malformed" in error_lower or "json" in error_lower:
                http_exception = create_error_response(
                    error_type="JSON Parsing Error",
                    message="The LLM response was truncated or malformed. This is often temporary - retry may succeed",
                    status_code=503,  # Service Unavailable - signals retry is appropriate
                    help_text="Retry the request. If issue persists, try reducing document size or using smaller chunks",
                    details={
                        "error_category": "truncation_or_delimiter",
                        "retry_recommended": True,
                        "suggested_model": "gemini-2.5-pro"
                    }
                )
            elif "timeout" in error_lower or "connection" in error_lower:
                http_exception = create_error_response(
                    error_type="Service Timeout",
                    message="The extraction service timed out. The document may be too large or complex",
                    status_code=503,
                    help_text="Consider breaking large documents into smaller parts"
                )
            else:
                # Generic error - but include more details in logs
                logger.error(f"Full error details: {error_str}", exc_info=True)
                http_exception = create_error_response(
                    error_type="Extraction Service Error",
                    message=f"Document extraction failed: {error_str[:200]}",
                    status_code=503,
                    help_text="Check server logs for more details. This may be due to LLM service issues"
                )
            
            # Extract message from the exception
            step_functions_status_code = http_exception.status_code
            step_functions_message = extract_message_from_http_exception(http_exception)
            raise http_exception
        
        # Validate extraction result
        if not isinstance(extraction_result, (dict, list)):
            logger.error(f"Extraction returned invalid type: {type(extraction_result)}")
            # Create HTTPException first to get the proper message
            http_exception = create_error_response(
                error_type="Invalid Extraction Result",
                message="Extraction service returned invalid data format",
                status_code=500,
                help_text="Please contact support if this issue persists"
            )
            # Extract message from the exception
            step_functions_status_code = http_exception.status_code
            step_functions_message = extract_message_from_http_exception(http_exception)
            raise http_exception
        
        # Calculate processing time
        processing_time = round((datetime.utcnow().timestamp() - datetime.utcnow().timestamp()) * 1000, 2)  # Will be calculated properly
        
        # Determine record count
        record_count = 0
        if isinstance(extraction_result, list):
            record_count = len(extraction_result)
        elif isinstance(extraction_result, dict):
            # If it's a dict, count items in the main array field (if exists)
            for key, value in extraction_result.items():
                if isinstance(value, list):
                    record_count = len(value)
                    break
        
        # ========== Extract usage_metadata BEFORE Step Functions (to avoid serialization errors) ==========
        # Extract usage metadata if available (check extraction_metadata or result structure)
        usage_metadata = None
        if isinstance(extraction_result, dict):
            # Check for usage metadata in extraction_metadata or directly in result
            extraction_metadata = extraction_result.get("extraction_metadata", {})
            if isinstance(extraction_metadata, dict):
                usage_metadata = extraction_metadata.get("usage_metadata")
            if not usage_metadata:
                usage_metadata = extraction_result.get("usage_metadata")
        
        # CRITICAL: Remove usage_metadata from extraction_result BEFORE Step Functions
        # The UsageMetadata object is not JSON serializable, so we must remove it before sending to Step Functions
        if isinstance(extraction_result, dict):
            if "usage_metadata" in extraction_result:
                del extraction_result["usage_metadata"]
            if "extraction_metadata" in extraction_result and isinstance(extraction_result["extraction_metadata"], dict):
                if "usage_metadata" in extraction_result["extraction_metadata"]:
                    del extraction_result["extraction_metadata"]["usage_metadata"]
        
        # ========== Success case - message will be set from response ==========
        # Message will be extracted from the success response
        
        # Prepare metadata
        metadata = {
            "filename": document_filename,
            "mime_type": document_mime_type,
            "record_count": record_count,
            "model_used": os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"),
            "extraction_id": extraction_id,
            "user_id": user_id,
            "orchestration": orchestration or "synchronous"
        }
        
        # Add Step Functions status to metadata if orchestration was "aws"
        if step_functions_status:
            metadata["step_functions"] = step_functions_status
        
        # Extract metering from usage_metadata (already extracted and cleaned above)
        logger.debug(f"📊 Generic document extraction - usage_metadata type: {type(usage_metadata)}, value: {usage_metadata}")
        
        # Get model name from environment (same as generic document extractor uses)
        model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
        
        # Extract metering from usage metadata (usage_metadata was extracted before Step Functions)
        metering = extract_metering_from_provider_response(
            usage_metadata,
            provider="google",
            model=model_name
        )
        logger.info(f"📊 Generic document extraction metering - prompt: {metering.get('prompt_tokens')}, completion: {metering.get('completion_tokens')}, total: {metering.get('total_tokens')}")
        
        # Store metering for Step Functions (will be used in finally block)
        step_functions_metering = metering
        
        # Return standardized success response with extraction results
        success_message = "Document extraction completed successfully"
        step_functions_status_code = 200
        step_functions_message = success_message
        
        return create_success_response(
            data=extraction_result,
            message=success_message,
            metadata=metadata,
            status_code=200,
            metering=metering
        )
        
    except HTTPException as e:
        # Extract status code and message from HTTPException (from API response)
        step_functions_status_code = e.status_code
        step_functions_message = extract_message_from_http_exception(e)
        # Re-raise HTTP exceptions as-is
        raise
    except ValueError as e:
        # User input errors (4xx)
        error_str = str(e)
        http_exception = None
        if "Invalid Google Gemini API key" in error_str or "API key" in error_str:
            http_exception = HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={
                    "error": "Invalid API key",
                    "message": "The Google Gemini API key is invalid or expired. Please get a new API key from https://makersuite.google.com/app/apikey and update your .env file.",
                    "help": "Update GOOGLE_API_KEY in .env file with a valid API key"
                }
            )
        else:
            http_exception = HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "Invalid input",
                    "message": error_str
                }
            )
        # Extract message from the exception
        step_functions_status_code = http_exception.status_code
        step_functions_message = extract_message_from_http_exception(http_exception)
        raise http_exception
    except Exception as e:
        # System errors (5xx) - don't expose internal details
        error_str = str(e)
        logger.error(f"Unexpected error in generic-document-extractor: {error_str}", exc_info=True)
        
        http_exception = None
        # Check for API key errors (using DRY helper)
        if any(keyword in error_str for keyword in ["API key not valid", "API_KEY_INVALID", "INVALID_ARGUMENT", "Invalid Google Gemini API key"]):
            http_exception = _handle_api_key_error(error_str)
        # Check for rate limit / service unavailable
        elif any(keyword in error_str.lower() for keyword in ['rate limit', '429', 'quota', '503', 'service unavailable', 'timeout']):
            http_exception = HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "Service temporarily unavailable",
                    "message": "The extraction service is temporarily unavailable. Please try again later."
                }
            )
        else:
            # Generic 500 error - sanitized message
            http_exception = HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "error": "Internal server error",
                    "message": "An unexpected error occurred during document extraction. Please try again or contact support."
                }
            )
        
        # Extract message from the exception
        step_functions_status_code = http_exception.status_code
        step_functions_message = extract_message_from_http_exception(http_exception)
        raise http_exception
    finally:
        # ========== Orchestration Handling - Send to Step Functions for ALL cases ==========
        # If orchestration is "aws", send extraction results to Step Functions (success or failure)
        # This runs regardless of whether the request succeeded or failed
        if orchestration and orchestration.lower() == "aws":
            # Check if this was a chunked extraction that already sent results incrementally
            is_chunked = False
            if isinstance(extraction_result, dict):
                metadata = extraction_result.get("extraction_metadata", {})
                if isinstance(metadata, dict) and (metadata.get("total_chunks_processed", 0) > 0 or metadata.get("chunks_processed", 0) > 0):
                    is_chunked = True
            
            if is_chunked:
                logger.info(f"⏭️ Incremental results already sent for {extraction_id}, skipping final bundle trigger.")
                step_functions_status = {
                    "triggered": True,
                    "status": "incremental_success",
                    "message": "All chunks sent to Step Functions incrementally"
                }
                return 
            
            logger.info(f"🚀 Orchestration mode: AWS Step Functions - sending final/single result (extraction_id: {extraction_id}, user_id: {user_id}, status_code: {step_functions_status_code})")
            
            # Get Step Functions ARN from input payload
            state_machine_arn = step_function_arn
            if not state_machine_arn:
                logger.warning(
                    "⚠️ step_function_arn not provided in payload - Step Functions not triggered"
                )
                step_functions_status = {
                    "triggered": False,
                    "status": "not_configured",
                    "message": "step_function_arn parameter not provided"
                }
            else:
                # Check if extractor exists before triggering Step Functions
                if extractor is None:
                    logger.warning("⚠️ Extractor not initialized - Step Functions not triggered")
                    step_functions_status = {
                        "triggered": False,
                        "status": "failed",
                        "message": "Extractor was not initialized before sending results"
                    }
                else:
                    # Prepare cleaned extraction_result for Step Functions
                    # Remove extraction_metadata, document_source, extraction_config, aws_config
                    # If extraction_result has a "data" key, use that directly (for array/object schemas)
                    
                    cleaned_extraction_result = None
                    
                    if extraction_result is not None:
                        if isinstance(extraction_result, dict):
                            # Create a copy to avoid modifying the original
                            cleaned_extraction_result = extraction_result.copy()
                            
                            # Remove extraction_metadata if it exists
                            if "extraction_metadata" in cleaned_extraction_result:
                                del cleaned_extraction_result["extraction_metadata"]
                            
                            # If extraction_result has a "data" key (array/object schema), use that directly
                            # Otherwise, use the extraction_result itself (without extraction_metadata)
                            if "data" in cleaned_extraction_result:
                                cleaned_extraction_result = cleaned_extraction_result["data"]
                        elif isinstance(extraction_result, list):
                            # If it's already a list, use it directly
                            cleaned_extraction_result = extraction_result
                        else:
                            # For any other type, use as-is
                            cleaned_extraction_result = extraction_result
                    else:
                        # No extraction result (error case) - this is expected for failures
                        cleaned_extraction_result = None
                    
                    # Ensure we have default values if something went wrong very early
                    if step_functions_status_code is None:
                        step_functions_status_code = 500
                    if step_functions_message is None:
                        step_functions_message = "An unexpected error occurred"
                    
                    # Ensure filename and mime_type have defaults if not set
                    final_filename = document_filename if document_filename else None
                    final_mime_type = document_mime_type if document_mime_type else None
                    
                    # Extract metering if not already extracted (for error cases where extraction started but failed)
                    if step_functions_metering is None and usage_metadata is not None:
                        model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
                        step_functions_metering = extract_metering_from_provider_response(
                            usage_metadata,
                            provider="google",
                            model=model_name
                        )
                        logger.debug(f"📊 Extracted metering in finally block for Step Functions - prompt: {step_functions_metering.get('prompt_tokens')}, completion: {step_functions_metering.get('completion_tokens')}, total: {step_functions_metering.get('total_tokens')}")
                    
                    # Prepare input data for Step Functions with new structure
                    # This payload is sent for BOTH success and failure cases
                    step_functions_input = {
                        "user_input": {
                            "original_request": {
                                "extraction_id": extraction_id,
                                "user_id": user_id,
                                "s3_key": s3_key,
                                "bucket": bucket,
                                "aws_region": aws_region,
                                "aws_access_key_id": aws_access_key_id,
                                "aws_secret_access_key": aws_secret_access_key,
                                "retry_count": retry_count,
                                "instructions": instructions_text if 'instructions_text' in locals() else None,
                                "json_schema": json_schema,
                                "orchestration": orchestration,
                                "email_thread": None,
                                "extraction_type": None,
                                "input_source": None,
                                "is_temporary_s3_key": None,
                                "schema_name": schema_name,
                                "context_json": context_json,
                                "s3_url": s3_url,
                                "use_gemini_file_api": use_gemini_file_api_bool if 'use_gemini_file_api_bool' in locals() else True,
                                "filename": final_filename,
                                "mime_type": final_mime_type
                            }
                        },
                        "extraction_result": cleaned_extraction_result,
                        "status_code": step_functions_status_code,
                        "message": step_functions_message,
                        "metering": step_functions_metering,
                        "extraction_done": True
                    }
                    
                    # Trigger Step Functions execution with extraction results
                    try:
                        execution_result = extractor.trigger_step_functions_execution(
                            state_machine_arn=state_machine_arn,
                            input_data=step_functions_input,
                            execution_name=extraction_id or f"extraction-{uuid.uuid4().hex[:8]}",
                            aws_region=aws_region,
                            aws_access_key_id=aws_access_key_id,
                            aws_secret_access_key=aws_secret_access_key
                        )
                        
                        logger.info(f"✅ Step Functions execution triggered: {execution_result.get('execution_arn')} (status_code: {step_functions_status_code})")
                        
                        # Success - include execution details
                        step_functions_status = {
                            "triggered": True,
                            "status": "success",
                            "execution_arn": execution_result.get("execution_arn"),
                            "execution_name": execution_result.get("execution_name"),
                            "start_date": execution_result.get("start_date"),
                            "state_machine_arn": state_machine_arn,
                            "message": "Step Functions execution triggered successfully"
                        }
                        return 
                        
                    except ValueError as e:
                        # Invalid ARN or input - log but don't fail the request
                        error_str = str(e)
                        logger.error(f"❌ Failed to trigger Step Functions (invalid input): {error_str}")
                        step_functions_status = {
                            "triggered": False,
                            "status": "failed",
                            "error_type": "invalid_input",
                            "message": error_str
                        }
                    except RuntimeError as e:
                        # AWS service errors - log but don't fail the request
                        error_str = str(e)
                        logger.error(f"❌ Failed to trigger Step Functions (service error): {error_str}", exc_info=True)
                        step_functions_status = {
                            "triggered": False,
                            "status": "failed",
                            "error_type": "service_error",
                            "message": error_str
                        }
                    except Exception as e:
                        # Any other error - log but don't fail the request
                        error_str = str(e)
                        logger.error(f"❌ Failed to trigger Step Functions (unexpected error): {error_str}", exc_info=True)
                        step_functions_status = {
                            "triggered": False,
                            "status": "failed",
                            "error_type": "unexpected_error",
                            "message": error_str
                        }


# ==================== Email Thread Extractor Endpoint ====================

@app.post("/email-extractor")
async def email_extractor(
    email_thread: Optional[str] = Form(None, description="Email thread JSON containing 'emails' array with email objects - OPTIONAL if s3_key is provided"),
    instructions: Optional[str] = Form(None, description="Instructions text (markdown/text string with extraction instructions) - OPTIONAL"),
    json_schema: Optional[str] = Form(None, description="JSON Schema as text string (defines the expected output structure) - OPTIONAL"),
    s3_key: Optional[str] = Form(None, description="S3 object key pointing to email thread JSON file - OPTIONAL (takes priority over email_thread)"),
    bucket: Optional[str] = Form(None, description="S3 bucket name - REQUIRED if s3_key is provided"),
    extraction_id: Optional[str] = Form(None, description="Extraction ID - unique identifier for this extraction request"),
    user_id: Optional[str] = Form(None, description="User ID - identifier for the user making the request"),
    orchestration: Optional[str] = Form(None, description="Orchestration type - 'aws' for Step Functions, 'kafka' for Kafka (currently only 'aws' is supported)"),
    step_function_arn: Optional[str] = Form(None, description="AWS Step Functions State Machine ARN - REQUIRED if orchestration='aws'"),
    aws_region: Optional[str] = Form(None, description="AWS region - REQUIRED if orchestration='aws' or s3_key is provided"),
    aws_access_key_id: Optional[str] = Form(None, description="AWS access key ID - REQUIRED if orchestration='aws' or s3_key is provided"),
    aws_secret_access_key: Optional[str] = Form(None, description="AWS secret access key - REQUIRED if orchestration='aws' or s3_key is provided"),
    retry_count: Optional[int] = Form(None, description="Retry count for this extraction request"),
    schema_name: Optional[str] = Form(None, description="Schema name for the document type"),
    context_json: Optional[str] = Form(None, description="Context JSON with account/workspace/control unit metadata")
):
    """
    Email Thread Extractor - Extract structured data from email conversations.

    This endpoint extracts enquiry-related parameters from email threads using:
    1. Email thread JSON (inline or from S3)
    2. Instructions string (text/markdown string with extraction instructions)
    3. JSON Schema (defines the expected output structure)

    **Email Thread Source Handling:**
    - S3 file can be JSON or plain text (auto-detected)
    - If only s3_key is provided: downloads and uses content from S3
    - If only email_thread is provided: uses inline content (JSON or plain text)
    - If both are provided: concatenates content from both sources (S3 first, then inline).
      If both are JSON with 'emails' arrays, the emails are merged into a single array.

    **At least one source must be provided (s3_key OR email_thread).**

    **Email Thread Format:**
    ```json
    {
      "transport_type": "sea",
      "transport_mode": "import",
      "emails": [
        {
          "sender": {"name": "...", "email": "..."},
          "recipients": {"to": [...], "cc": [...]},
          "email_subject": "...",
          "html_content": "...",
          "email_date": "...",
          "attachments": []
        }
      ]
    }
    ```

    **Parameters:**
    - email_thread: JSON string containing email thread data (optional if s3_key provided)
    - instructions: Extraction instructions (optional)
    - json_schema: Output JSON schema (optional)
    - s3_key: S3 object key pointing to email thread JSON file (optional, takes priority over email_thread)
    - bucket: S3 bucket name (required if s3_key is provided)
    - extraction_id: Unique identifier for this extraction request (optional)
    - user_id: Identifier for the user making the request (optional)
    - orchestration: 'aws' to trigger Step Functions (optional)
    - step_function_arn: Step Functions ARN (required if orchestration='aws')
    - aws_region, aws_access_key_id, aws_secret_access_key: AWS credentials (for S3 and/or Step Functions)

    **Returns:**
    - Extracted data in the structure defined by the JSON schema
    - Metering information (token usage)
    """
    # Variables to track status and message for Step Functions
    step_functions_status_code = 200
    step_functions_message = "Email thread extraction completed successfully"
    extraction_result = None
    step_functions_status = None
    usage_metadata = None
    step_functions_metering = None
    extractor = None
    email_thread_text = None
    email_thread_data = None

    try:
        # ========== 1. Request & Input Basics ==========

        # Validate API key (using DRY helper)
        api_key = _validate_api_key()

        logger.info(
            f"📥 /email-extractor request — "
            f"extraction_id={extraction_id}, user_id={user_id}, "
            f"s3_key={s3_key}, bucket={bucket}, aws_region={aws_region}, "
            f"schema_name={schema_name}, retry_count={retry_count}, "
            f"orchestration={orchestration}, step_function_arn={step_function_arn}, "
            f"has_email_thread={'yes' if email_thread else 'no'}, "
            f"has_json_schema={'yes' if json_schema else 'no'}, has_instructions={'yes' if instructions else 'no'}"
        )

        # Initialize generic extractor
        try:
            extractor = GenericDocumentExtractor()
        except RuntimeError as e:
            error_msg = str(e)
            if "API key" in error_msg or "GOOGLE_API_KEY" in error_msg:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail={
                        "error": "API key not configured",
                        "message": "Please set GOOGLE_API_KEY in .env file or environment variables."
                    }
                )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "error": "Extractor initialization failed",
                    "message": str(e)
                }
            )

        # ========== 2. Resolve Email Thread Source (S3 Key + Inline, concatenated if both present) ==========
        s3_email_thread_data = None
        s3_email_thread_text = None
        inline_email_thread_data = None

        # Priority 1: Download from S3 if s3_key is provided
        if s3_key:
            # Validate required parameters for S3 key download
            if not bucket:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": "Missing required parameter",
                        "message": "bucket is required when s3_key is provided."
                    }
                )

            # Validate credentials - if one is provided, both must be provided
            if (aws_access_key_id and not aws_secret_access_key) or (aws_secret_access_key and not aws_access_key_id):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": "Invalid credentials",
                        "message": "Both aws_access_key_id and aws_secret_access_key must be provided together, or neither."
                    }
                )

            logger.info(f"📥 Attempting to download email thread from S3 key: {s3_key} (bucket: {bucket}, region: {aws_region or 'not provided'})")
            try:
                s3_bytes, s3_mime, s3_filename = extractor.download_document(
                    s3_key=s3_key,
                    bucket=bucket,
                    aws_region=aws_region,
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key
                )
                if s3_bytes:
                    s3_content_str = s3_bytes.decode("utf-8")
                    logger.info(f"✅ Successfully downloaded from S3: {s3_filename} ({len(s3_content_str)} characters, content_type: {s3_mime})")
                    # Try parsing as JSON first; if it fails, treat as plain text
                    try:
                        s3_email_thread_data = json.loads(s3_content_str)
                        logger.info(f"📧 S3 content parsed as JSON ({len(s3_email_thread_data.get('emails', []))} emails)")
                    except (json.JSONDecodeError, AttributeError):
                        s3_email_thread_text = s3_content_str
                        logger.info(f"📧 S3 content treated as plain text ({len(s3_content_str)} characters)")
                else:
                    logger.warning("⚠️ Failed to download email thread from S3 key")
            except HTTPException:
                raise
            except Exception as e:
                logger.warning(f"⚠️ Error downloading email thread from S3 key: {e}")

        # Source 2: Parse inline email_thread if provided
        if email_thread:
            try:
                inline_email_thread_data = json.loads(email_thread)
                logger.info(f"✅ Parsed inline email thread as JSON ({len(email_thread)} characters)")
            except json.JSONDecodeError:
                # Inline email_thread is not valid JSON - treat as plain text and append later
                logger.info(f"📧 Inline email_thread treated as plain text ({len(email_thread)} characters)")

        # Validate that at least one source is available
        if not s3_email_thread_data and not s3_email_thread_text and not inline_email_thread_data and not email_thread:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "Missing required field",
                    "message": "Either email_thread or s3_key must be provided."
                }
            )

        # ========== 3. Format Email Thread ==========
        logger.info("📧 Formatting email thread for extraction")
        email_thread_text_parts = []

        # Handle JSON sources (S3 JSON + inline JSON): merge emails if both present
        if s3_email_thread_data and inline_email_thread_data:
            email_thread_data = s3_email_thread_data.copy()
            s3_emails = s3_email_thread_data.get("emails", [])
            inline_emails = inline_email_thread_data.get("emails", [])
            email_thread_data["emails"] = s3_emails + inline_emails
            logger.info(f"📧 Merged JSON email threads: {len(s3_emails)} (S3) + {len(inline_emails)} (inline) = {len(email_thread_data['emails'])} total emails")
        elif s3_email_thread_data:
            email_thread_data = s3_email_thread_data
        elif inline_email_thread_data:
            email_thread_data = inline_email_thread_data
        else:
            email_thread_data = None

        # Format the merged JSON data if available
        if email_thread_data:
            try:
                email_thread_text_parts.append(_format_email_thread_for_extraction(email_thread_data))
                logger.info(f"✅ JSON email thread formatted ({len(email_thread_data.get('emails', []))} emails)")
            except ValueError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": "Invalid email_thread format",
                        "message": str(e)
                    }
                )

        # Append S3 plain text content if present
        if s3_email_thread_text:
            email_thread_text_parts.append(s3_email_thread_text)

        # Append inline plain text content if it wasn't parsed as JSON
        if email_thread and not inline_email_thread_data:
            email_thread_text_parts.append(email_thread)

        email_thread_text = "\n\n".join(email_thread_text_parts)
        logger.info(f"✅ Final email thread text ready ({len(email_thread_text)} characters)")

        # Process instructions (OPTIONAL)
        instructions_text = None
        if instructions is not None:
            instructions_text = instructions.strip() if instructions else None
            if not instructions_text:
                instructions_text = None  # Treat empty string as missing

        # If orchestration is "kafka", log that it's not yet supported
        if orchestration and orchestration.lower() == "kafka":
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail={
                    "error": "Kafka orchestration not yet implemented",
                    "message": "Kafka orchestration is planned but not yet available. Currently only 'aws' orchestration is supported."
                }
            )

        # Process JSON schema (OPTIONAL) - accept as text string
        schema_bytes = _process_json_schema(json_schema)

        # ========== 3. Extract Data from Email Thread ==========
        try:
            logger.info("📧 Using extract_from_text for email thread extraction")
            extraction_result = await extractor.extract_from_text(
                text_content=email_thread_text,
                instructions=instructions_text,  # Can be None
                json_schema_file_bytes=schema_bytes,  # Can be None
                content_source="email_thread"
            )
        except ValueError as e:
            # User input errors (4xx)
            error_str = str(e)
            http_exception = create_error_response(
                error_type="Invalid Input",
                message=error_str,
                status_code=400,
                help_text="Please check your input parameters and try again"
            )
            step_functions_status_code = http_exception.status_code
            step_functions_message = extract_message_from_http_exception(http_exception)
            raise http_exception
        except RuntimeError as e:
            # System/LLM errors (5xx)
            error_str = str(e)
            error_lower = error_str.lower()
            logger.error(f"Extraction failed: {error_str}", exc_info=True)

            http_exception = None
            if "api key" in error_lower or "invalid" in error_lower and "key" in error_lower:
                http_exception = create_error_response(
                    error_type="Invalid API Key",
                    message="The Google Gemini API key is invalid or expired",
                    status_code=401,
                    help_text="Update GOOGLE_API_KEY in .env file with a valid API key from https://makersuite.google.com/app/apikey"
                )
            elif "rate limit" in error_lower or "429" in error_str or "quota" in error_lower:
                http_exception = create_error_response(
                    error_type="Rate Limit Exceeded",
                    message="API rate limit exceeded. Please wait a moment and try again",
                    status_code=429,
                    help_text="Consider upgrading your API tier or reducing request frequency"
                )
            else:
                logger.error(f"Full error details: {error_str}", exc_info=True)
                http_exception = create_error_response(
                    error_type="Extraction Service Error",
                    message=f"Email thread extraction failed: {error_str[:200]}",
                    status_code=503,
                    help_text="Check server logs for more details. This may be due to LLM service issues"
                )

            step_functions_status_code = http_exception.status_code
            step_functions_message = extract_message_from_http_exception(http_exception)
            raise http_exception

        # Validate extraction result
        if not isinstance(extraction_result, (dict, list)):
            logger.error(f"Extraction returned invalid type: {type(extraction_result)}")
            http_exception = create_error_response(
                error_type="Invalid Extraction Result",
                message="Extraction service returned invalid data format",
                status_code=500,
                help_text="Please contact support if this issue persists"
            )
            step_functions_status_code = http_exception.status_code
            step_functions_message = extract_message_from_http_exception(http_exception)
            raise http_exception

        # Determine record count
        record_count = 0
        if isinstance(extraction_result, list):
            record_count = len(extraction_result)
        elif isinstance(extraction_result, dict):
            for key, value in extraction_result.items():
                if isinstance(value, list):
                    record_count = len(value)
                    break

        # ========== Extract usage_metadata ==========
        usage_metadata = None
        if isinstance(extraction_result, dict):
            extraction_metadata = extraction_result.get("extraction_metadata", {})
            if isinstance(extraction_metadata, dict):
                usage_metadata = extraction_metadata.get("usage_metadata")
            if not usage_metadata:
                usage_metadata = extraction_result.get("usage_metadata")

        # Remove usage_metadata from extraction_result before Step Functions
        if isinstance(extraction_result, dict):
            if "usage_metadata" in extraction_result:
                del extraction_result["usage_metadata"]
            if "extraction_metadata" in extraction_result and isinstance(extraction_result["extraction_metadata"], dict):
                if "usage_metadata" in extraction_result["extraction_metadata"]:
                    del extraction_result["extraction_metadata"]["usage_metadata"]

        # Prepare metadata
        metadata = {
            "content_source": "email_thread",
            "email_count": len(email_thread_data.get("emails", [])) if email_thread_data else 0,
            "transport_type": email_thread_data.get("transport_type") if email_thread_data else None,
            "transport_mode": email_thread_data.get("transport_mode") if email_thread_data else None,
            "record_count": record_count,
            "model_used": os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"),
            "extraction_id": extraction_id,
            "user_id": user_id,
            "orchestration": orchestration or "synchronous"
        }

        if step_functions_status:
            metadata["step_functions"] = step_functions_status

        # Get model name from environment
        model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))

        # Extract metering from usage metadata
        metering = extract_metering_from_provider_response(
            usage_metadata,
            provider="google",
            model=model_name
        )
        logger.info(f"📊 Email thread extraction metering - prompt: {metering.get('prompt_tokens')}, completion: {metering.get('completion_tokens')}, total: {metering.get('total_tokens')}")

        step_functions_metering = metering

        # Return success response
        success_message = "Email thread extraction completed successfully"
        step_functions_status_code = 200
        step_functions_message = success_message

        return create_success_response(
            data=extraction_result,
            message=success_message,
            metadata=metadata,
            status_code=200,
            metering=metering
        )

    except HTTPException as e:
        step_functions_status_code = e.status_code
        step_functions_message = extract_message_from_http_exception(e)
        raise
    except ValueError as e:
        error_str = str(e)
        http_exception = HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "Invalid input",
                "message": error_str
            }
        )
        step_functions_status_code = http_exception.status_code
        step_functions_message = extract_message_from_http_exception(http_exception)
        raise http_exception
    except Exception as e:
        error_str = str(e)
        logger.error(f"Unexpected error in email-thread-extractor: {error_str}", exc_info=True)

        http_exception = HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Internal server error",
                "message": "An unexpected error occurred during email thread extraction. Please try again or contact support."
            }
        )

        step_functions_status_code = http_exception.status_code
        step_functions_message = extract_message_from_http_exception(http_exception)
        raise http_exception
    finally:
        # ========== Orchestration Handling - Send to Step Functions ==========
        if orchestration and orchestration.lower() == "aws":
            logger.info(f"🚀 Orchestration mode: AWS Step Functions - sending results (extraction_id: {extraction_id}, user_id: {user_id}, status_code: {step_functions_status_code})")

            state_machine_arn = step_function_arn
            if not state_machine_arn:
                logger.warning("⚠️ step_function_arn not provided in payload - Step Functions not triggered")
                step_functions_status = {
                    "triggered": False,
                    "status": "not_configured",
                    "message": "step_function_arn parameter not provided"
                }
            else:
                if extractor is None:
                    logger.warning("⚠️ Extractor not initialized - Step Functions not triggered")
                    step_functions_status = {
                        "triggered": False,
                        "status": "failed",
                        "message": "Extractor was not initialized before sending results"
                    }
                else:
                    # Prepare cleaned extraction_result for Step Functions
                    cleaned_extraction_result = None

                    if extraction_result is not None:
                        if isinstance(extraction_result, dict):
                            cleaned_extraction_result = extraction_result.copy()
                            if "extraction_metadata" in cleaned_extraction_result:
                                del cleaned_extraction_result["extraction_metadata"]
                            if "data" in cleaned_extraction_result:
                                cleaned_extraction_result = cleaned_extraction_result["data"]
                        elif isinstance(extraction_result, list):
                            cleaned_extraction_result = extraction_result
                        else:
                            cleaned_extraction_result = extraction_result
                    else:
                        cleaned_extraction_result = None

                    if step_functions_status_code is None:
                        step_functions_status_code = 500
                    if step_functions_message is None:
                        step_functions_message = "An unexpected error occurred"

                    # Extract metering if not already extracted
                    if step_functions_metering is None and usage_metadata is not None:
                        model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
                        step_functions_metering = extract_metering_from_provider_response(
                            usage_metadata,
                            provider="google",
                            model=model_name
                        )

                    # Prepare input data for Step Functions
                    step_functions_input = {
                        "user_input": {
                            "original_request": {
                                "extraction_id": extraction_id,
                                "user_id": user_id,
                                "s3_key": s3_key,
                                "bucket": bucket,
                                "aws_region": aws_region,
                                "aws_access_key_id": aws_access_key_id,
                                "aws_secret_access_key": aws_secret_access_key,
                                "retry_count": retry_count,
                                "instructions": instructions_text if 'instructions_text' in locals() else None,
                                "json_schema": json_schema,
                                "orchestration": orchestration,
                                "email_thread": email_thread,
                                "extraction_type": None,
                                "input_source": None,
                                "is_temporary_s3_key": None,
                                "schema_name": schema_name,
                                "context_json": context_json,
                                "content_source": "email_thread",
                                "email_count": len(email_thread_data.get("emails", [])) if email_thread_data else 0
                            }
                        },
                        "extraction_result": cleaned_extraction_result,
                        "status_code": step_functions_status_code,
                        "message": step_functions_message,
                        "metering": step_functions_metering,
                        "extraction_done": True
                    }

                    # Trigger Step Functions execution
                    try:
                        execution_result = extractor.trigger_step_functions_execution(
                            state_machine_arn=state_machine_arn,
                            input_data=step_functions_input,
                            execution_name=extraction_id or f"email-extraction-{uuid.uuid4().hex[:8]}",
                            aws_region=aws_region,
                            aws_access_key_id=aws_access_key_id,
                            aws_secret_access_key=aws_secret_access_key
                        )

                        logger.info(f"✅ Step Functions execution triggered: {execution_result.get('execution_arn')} (status_code: {step_functions_status_code})")

                        step_functions_status = {
                            "triggered": True,
                            "status": "success",
                            "execution_arn": execution_result.get("execution_arn"),
                            "execution_name": execution_result.get("execution_name"),
                            "start_date": execution_result.get("start_date"),
                            "state_machine_arn": state_machine_arn,
                            "message": "Step Functions execution triggered successfully"
                        }

                    except ValueError as e:
                        error_str = str(e)
                        logger.error(f"❌ Failed to trigger Step Functions (invalid input): {error_str}")
                        step_functions_status = {
                            "triggered": False,
                            "status": "failed",
                            "error_type": "invalid_input",
                            "message": error_str
                        }
                    except RuntimeError as e:
                        error_str = str(e)
                        logger.error(f"❌ Failed to trigger Step Functions (service error): {error_str}", exc_info=True)
                        step_functions_status = {
                            "triggered": False,
                            "status": "failed",
                            "error_type": "service_error",
                            "message": error_str
                        }
                    except Exception as e:
                        error_str = str(e)
                        logger.error(f"❌ Failed to trigger Step Functions (unexpected error): {error_str}", exc_info=True)
                        step_functions_status = {
                            "triggered": False,
                            "status": "failed",
                            "error_type": "unexpected_error",
                            "message": error_str
                        }

# ==================== Signature Extractor Endpoint ====================

@app.post("/signature-extractor")
async def signature_extractor(
    email_thread: Optional[str] = Form(None, description="Email thread JSON containing 'emails' array - OPTIONAL if s3_key is provided"),
    instructions: Optional[str] = Form(None, description="Custom extraction instructions - OPTIONAL"),
    json_schema: Optional[str] = Form(None, description="Custom JSON schema for extraction - OPTIONAL"),
    s3_key: Optional[str] = Form(None, description="S3 object key pointing to email thread JSON file - OPTIONAL"),
    bucket: Optional[str] = Form(None, description="S3 bucket name - REQUIRED if s3_key is provided"),
    extraction_id: Optional[str] = Form(None, description="Extraction ID - unique identifier"),
    user_id: Optional[str] = Form(None, description="User ID - identifier for the user"),
    orchestration: Optional[str] = Form(None, description="Orchestration type (e.g., 'aws')"),
    step_function_arn: Optional[str] = Form(None, description="AWS Step Functions ARN"),
    aws_region: Optional[str] = Form(None, description="AWS region"),
    aws_access_key_id: Optional[str] = Form(None, description="AWS access key ID"),
    aws_secret_access_key: Optional[str] = Form(None, description="AWS secret access key"),
    retry_count: Optional[int] = Form(None, description="Retry count for this extraction request"),
    schema_name: Optional[str] = Form(None, description="Schema name for the document type"),
    context_json: Optional[str] = Form(None, description="Context JSON with account/workspace/control unit metadata")
):
    """
    Signature Extractor - Extract professional contact details from email signatures in a thread.
    """
    # Reuse orchestration variables
    step_functions_status_code = 200
    step_functions_message = "Signature extraction completed successfully"
    extraction_result = None
    step_functions_status = None
    usage_metadata = None
    metering = None
    final_instructions = None
    extractor = None
    email_thread_data = None

    try:
        # 1. Validate API key
        api_key = _validate_api_key()

        logger.info(
            f"📥 /signature-extractor request — "
            f"extraction_id={extraction_id}, user_id={user_id}, "
            f"s3_key={s3_key}, bucket={bucket}, aws_region={aws_region}, "
            f"schema_name={schema_name}, retry_count={retry_count}, "
            f"orchestration={orchestration}, step_function_arn={step_function_arn}, "
            f"has_email_thread={'yes' if email_thread else 'no'}, "
            f"has_json_schema={'yes' if json_schema else 'no'}, has_instructions={'yes' if instructions else 'no'}"
        )

        # 2. Initialize extractor
        extractor = GenericDocumentExtractor()

        # 3. Resolve source (same logic as /email-extractor)
        s3_email_thread_data = None
        inline_email_thread_data = None

        if s3_key and s3_key != "string":
            logger.info(f"📥 Attempting to load email thread from S3: {bucket}/{s3_key}")
            if not bucket:
                raise HTTPException(status_code=400, detail="bucket is required when s3_key is provided.")
            
            s3_bytes, _, _ = extractor.download_document(
                s3_key=s3_key, bucket=bucket, aws_region=aws_region,
                aws_access_key_id=aws_access_key_id, aws_secret_access_key=aws_secret_access_key
            )
            if s3_bytes:
                content_str = s3_bytes.decode("utf-8")
                try:
                    s3_email_thread_data = json.loads(content_str)
                    logger.info("✅ Loaded email thread from S3")
                except json.JSONDecodeError as e:
                    logger.warning(f"⚠️ Failed to parse S3 content as JSON: {e}")
                    pass

        if email_thread and email_thread != "string":
            logger.info(f"📥 Received inline email_thread (length: {len(email_thread)})")
            try:
                # First try standard JSON load
                inline_email_thread_data = json.loads(email_thread)
                logger.info("✅ Loaded email thread from direct JSON")
            except json.JSONDecodeError:
                # If it failed, check if it's escaped (common in some exports)
                logger.warning("⚠️ Inline JSON parse failed, attempting robust repair...")
                try:
                    # Robust Repair: Wrap as a string literal and let JSON unescape it correctly
                    # This is MUCH safer than string.replace('\\"', '"') because it handles content escapes
                    
                    # Case 1: Already wrapped in quotes e.g. "{\"emails\":...}"
                    temp_input = email_thread.strip()
                    if temp_input.startswith('"') and temp_input.endswith('"'):
                        logger.info("🔧 Detected string-wrapped JSON, double loads...")
                        unescaped = json.loads(temp_input) # unescapes to e.g. {"emails":...}
                        inline_email_thread_data = json.loads(unescaped)
                        logger.info("✅ Successfully double-loaded JSON")
                    
                    # Case 2: Escaped but not wrapped in quotes e.g. {\"emails\":...} (starts with { and has \")
                    elif temp_input.startswith('{\\"') or '\\"' in temp_input:
                        logger.info("🔧 Detected escaped but unquoted JSON, wrapping and unescaping...")
                        # Wrap and unescape once
                        unescaped = json.loads('"' + temp_input + '"')
                        # Then parse as dict
                        inline_email_thread_data = json.loads(unescaped)
                        logger.info("✅ Successfully repaired and decoded escaped JSON")
                except Exception as repair_err:
                    logger.error(f"❌ JSON repair failed: {repair_err}")
                    pass
            
            # If after load we still have a string (was doubly stringified)
            if isinstance(inline_email_thread_data, str):
                try:
                    inline_email_thread_data = json.loads(inline_email_thread_data)
                    logger.info("✅ Loaded from doubly nested string (final pass)")
                except:
                    pass

        # Combine data
        if s3_email_thread_data and inline_email_thread_data:
            email_thread_data = s3_email_thread_data.copy()
            # Ensure it's a dict and has 'emails'
            if isinstance(inline_email_thread_data, dict):
                email_thread_data["emails"] = s3_email_thread_data.get("emails", []) + inline_email_thread_data.get("emails", [])
            elif isinstance(inline_email_thread_data, list):
                if "emails" not in email_thread_data:
                    email_thread_data["emails"] = []
                email_thread_data["emails"].extend(inline_email_thread_data)
        else:
            email_thread_data = s3_email_thread_data or inline_email_thread_data

        # Final check: if it's a list, wrap it in a dict
        if isinstance(email_thread_data, list):
            email_thread_data = {"emails": email_thread_data}

        if not email_thread_data or not isinstance(email_thread_data, dict) or not email_thread_data.get("emails"):
            logger.error(f"❌ Final email_thread_data is invalid or missing 'emails'. Type: {type(email_thread_data)}")
            raise HTTPException(status_code=400, detail="Valid email thread data with 'emails' array is required.")

        # 4. Prepare Signature Blocks for LLM
        formatted_signature_blocks = []
        for i, email in enumerate(email_thread_data.get("emails", [])):
            html = email.get("html_content") or ""
            sender = email.get("sender_name") or email.get("sender_mail") or f"Email {i+1}"
            msg_id = email.get("message_id", "unknown")
            
            sig_info = _extract_signature_block_from_html(html)
            block_text = f"Email {i+1} (From: {sender}, MessageID: {msg_id}):\n"
            block_text += f"Signature text: {sig_info['text']}\n"
            if sig_info['has_cid_images']:
                block_text += "[Note: CID image logo/banner is present in HTML]\n"
            
            formatted_signature_blocks.append(block_text)

        combined_signatures_text = "\n---\n".join(formatted_signature_blocks)

        # 5. Define Extraction Logic
        final_instructions = instructions or (
            "You are an expert at extracting professional contact details from email signature blocks. "
            "For each email provided, extract the sender's signature details into the specified JSON format. "
            "If a field is not found, return null. "
            "Note: 'text_with_image' signature_type should be used if the input mentions images are present."
        )
        
        final_schema_dict = None
        if json_schema:
            try:
                final_schema_dict = json.loads(json_schema)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Provided json_schema is not valid JSON.")
        else:
            final_schema_dict = {
                "type": "object",
                "properties": {
                    "signatures": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "message_id": {"type": "string"},
                                "sender_email": {"type": "string"},
                                "signature": {
                                    "type": "object",
                                    "properties": {
                                        "name": {"type": "string"},
                                        "designation": {"type": "string"},
                                        "company": {"type": "string"},
                                        "phone": {"type": "string"},
                                        "mobile": {"type": "string"},
                                        "direct": {"type": "string"},
                                        "fax": {"type": "string"},
                                        "email": {"type": "string"},
                                        "website": {"type": "string"},
                                        "address": {"type": "string"},
                                        "working_hours": {"type": "string"},
                                        "signature_type": {"type": "string", "enum": ["text", "text_with_image", "none"]}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        
        # 6. Call LLM
        extraction_result = await extractor.extract_from_text(
            text_content=combined_signatures_text,
            instructions=final_instructions,
            json_schema_file_bytes=json.dumps(final_schema_dict).encode('utf-8'),
            content_source="signature_extraction"
        )

        # 7. Metadata and Utility
        metadata = {
            "email_count": len(email_thread_data.get("emails", [])),
            "model_used": os.getenv("DOCUMENT_EXTRACTION_MODEL", "gemini-2.0-flash"),
            "extraction_id": extraction_id,
            "user_id": user_id
        }

        # Handle usage metadata and metering
        usage_metadata = None
        if isinstance(extraction_result, dict):
            # Extract usage_metadata for metering calculation
            usage_metadata = extraction_result.get("usage_metadata")
            
            # CRITICAL: Remove non-serializable UsageMetadata objects from response
            # These objects are added by the Gemini SDK and aren't plain JSON serializable
            if "usage_metadata" in extraction_result:
                del extraction_result["usage_metadata"]
            
            if "extraction_metadata" in extraction_result and isinstance(extraction_result["extraction_metadata"], dict):
                if "usage_metadata" in extraction_result["extraction_metadata"]:
                    del extraction_result["extraction_metadata"]["usage_metadata"]

        # Calculate metering for response (standardized format)
        metering = extract_metering_from_provider_response(
            usage_metadata, provider="google", 
            model=os.getenv("DOCUMENT_EXTRACTION_MODEL", "gemini-2.0-flash")
        )

        return create_success_response(
            data=extraction_result,
            message="Signature extraction completed successfully",
            metadata=metadata,
            status_code=200,
            metering=metering
        )

    except HTTPException as e:
        step_functions_status_code = e.status_code
        step_functions_message = extract_message_from_http_exception(e)
        raise
    except Exception as e:
        logger.error(f"❌ Signature extraction failed: {e}", exc_info=True)
        http_exception = HTTPException(status_code=500, detail=str(e))
        step_functions_status_code = http_exception.status_code
        step_functions_message = extract_message_from_http_exception(http_exception)
        raise http_exception
    finally:
        # ========== Orchestration Handling - Send to Step Functions ==========
        if orchestration and orchestration.lower() == "aws":
            logger.info(f"🚀 Orchestration mode: AWS Step Functions - sending results (extraction_id: {extraction_id}, user_id: {user_id}, status_code: {step_functions_status_code})")

            state_machine_arn = step_function_arn
            if not state_machine_arn:
                logger.warning("⚠️ step_function_arn not provided in payload - Step Functions not triggered")
            else:
                if extractor is None:
                    logger.warning("⚠️ Extractor not initialized - Step Functions not triggered")
                else:
                    # Prepare cleaned extraction_result for Step Functions
                    cleaned_extraction_result = extraction_result
                    if isinstance(extraction_result, dict):
                        cleaned_extraction_result = extraction_result.copy()
                        if "usage_metadata" in cleaned_extraction_result:
                            del cleaned_extraction_result["usage_metadata"]

                    # Prepare input data for Step Functions
                    step_functions_input = {
                        "user_input": {
                            "original_request": {
                                "extraction_id": extraction_id,
                                "user_id": user_id,
                                "s3_key": s3_key,
                                "bucket": bucket,
                                "aws_region": aws_region,
                                "aws_access_key_id": aws_access_key_id,
                                "aws_secret_access_key": aws_secret_access_key,
                                "retry_count": retry_count,
                                "instructions": final_instructions,
                                "json_schema": json_schema,
                                "orchestration": orchestration,
                                "email_thread": email_thread,
                                "extraction_type": None,
                                "input_source": None,
                                "is_temporary_s3_key": None,
                                "schema_name": schema_name,
                                "context_json": context_json,
                                "content_source": "signature_extraction",
                                "email_count": len(email_thread_data.get("emails", [])) if email_thread_data else 0
                            }
                        },
                        "extraction_result": cleaned_extraction_result,
                        "status_code": step_functions_status_code,
                        "message": step_functions_message,
                        "metering": metering,
                        "extraction_done": True,
                    }

                    # Trigger Step Functions execution
                    try:
                        extractor.trigger_step_functions_execution(
                            state_machine_arn=state_machine_arn,
                            input_data=step_functions_input,
                            execution_name=extraction_id or f"signature-extraction-{uuid.uuid4().hex[:8]}",
                            aws_region=aws_region,
                            aws_access_key_id=aws_access_key_id,
                            aws_secret_access_key=aws_secret_access_key
                        )
                        logger.info(f"✅ Step Functions execution triggered (status_code: {step_functions_status_code})")
                    except Exception as e:
                        logger.error(f"❌ Failed to trigger Step Functions: {e}")


# ==================== Email Extractor Auto (classify + DB schema/instructions + extract) ====================

@app.post("/email-extractor-auto")
async def email_extractor_auto(request: Request):
    """
    Classify email thread as request, quotation, or other; then extract using schema and instructions from DB.

    Accepts either **form-data** or **raw JSON** (Content-Type: application/json).

    **JSON body example:**
    ```json
    {
      "email_thread": { "sender_mail": "...", "sender_name": "...", "to_address": [...], "latest_message": "...", "email_subject": "..." },
      "schema_name": "my_app_schema"
    }
    ```
    Or send email_thread as a JSON string. schema_name, s3_key, bucket, aws_* are optional.

    - email_type: enquiry, quotation, or others. Enquiry uses document_type_id = 3.
    - schema_name: optional; DB schema for ai_document_types_master (from payload or DB_SCHEMA_NAME env).
    - If email_type is others (or no document_type_id configured): returns only email_type (no extraction).
    """
    step_functions_status_code = 200
    step_functions_message = "Email auto-extraction completed successfully"
    extraction_result = None
    step_functions_metering = None
    usage_metadata = None
    extractor = None
    email_thread_data = None
    extraction_id = None
    user_id = None
    orchestration = None
    step_function_arn = None
    retry_count = None
    schema_name = None
    context_json = None
    s3_key = None
    bucket = None
    aws_region = None
    aws_access_key_id = None
    aws_secret_access_key = None

    try:
        _validate_api_key()

        # ---------- Parse body: JSON (raw) or form-data ----------
        content_type = (request.headers.get("content-type") or "").lower()
        email_thread = None
        inline_email_thread_data = None

        if "application/json" in content_type:
            body = await request.json()
            if not isinstance(body, dict):
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": "JSON body must be an object"})
            extraction_id = body.get("extraction_id")
            user_id = body.get("user_id")
            orchestration = body.get("orchestration")
            step_function_arn = body.get("step_function_arn")
            retry_count = body.get("retry_count")
            schema_name = body.get("schema_name")
            context_json = body.get("context_json")
            s3_key = body.get("s3_key")
            bucket = body.get("bucket")
            aws_region = body.get("aws_region")
            aws_access_key_id = body.get("aws_access_key_id")
            aws_secret_access_key = body.get("aws_secret_access_key")
            raw_email_thread = body.get("email_thread")
            if raw_email_thread is not None:
                if isinstance(raw_email_thread, dict):
                    inline_email_thread_data = raw_email_thread
                elif isinstance(raw_email_thread, list):
                    inline_email_thread_data = {"emails": raw_email_thread}
                else:
                    email_thread = str(raw_email_thread)
        else:
            form = await request.form()
            extraction_id = form.get("extraction_id")
            user_id = form.get("user_id")
            orchestration = form.get("orchestration")
            step_function_arn = form.get("step_function_arn")
            retry_count = form.get("retry_count")
            schema_name = form.get("schema_name")
            context_json = form.get("context_json")
            email_thread = form.get("email_thread")
            s3_key = form.get("s3_key")
            bucket = form.get("bucket")
            aws_region = form.get("aws_region")
            aws_access_key_id = form.get("aws_access_key_id")
            aws_secret_access_key = form.get("aws_secret_access_key")

        logger.info(
            f"📥 /email-extractor-auto request — "
            f"extraction_id={extraction_id}, user_id={user_id}, "
            f"s3_key={s3_key}, bucket={bucket}, aws_region={aws_region}, "
            f"schema_name={schema_name}, retry_count={retry_count}, "
            f"orchestration={orchestration}, step_function_arn={step_function_arn}, "
            f"has_email_thread={'yes' if (email_thread or inline_email_thread_data) else 'no'}"
        )

        # ---------- Resolve email thread to text ----------
        s3_email_thread_data = None
        s3_email_thread_text = None

        if s3_key:
            if not bucket:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"error": "Missing parameter", "message": "bucket is required when s3_key is provided."}
                )
            try:
                extractor_for_s3 = GenericDocumentExtractor()
                s3_bytes, _, _ = extractor_for_s3.download_document(
                    s3_key=s3_key,
                    bucket=bucket,
                    aws_region=aws_region,
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key,
                )
                if s3_bytes:
                    s3_content_str = s3_bytes.decode("utf-8")
                    try:
                        s3_email_thread_data = json.loads(s3_content_str)
                    except json.JSONDecodeError:
                        s3_email_thread_text = s3_content_str
            except HTTPException:
                raise
            except Exception as e:
                logger.warning(f"S3 download failed for email-extractor-auto: {e}")
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"error": "S3 download failed", "message": str(e)}
                )

        if email_thread:
            try:
                parsed = json.loads(email_thread)
                # Accept top-level array of emails as { "emails": parsed }
                inline_email_thread_data = {"emails": parsed} if isinstance(parsed, list) else parsed
            except json.JSONDecodeError:
                pass

        if not s3_email_thread_data and not s3_email_thread_text and not inline_email_thread_data and not email_thread:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "Missing field", "message": "Either email_thread or s3_key must be provided."}
            )

        email_thread_data = None
        if s3_email_thread_data and inline_email_thread_data:
            email_thread_data = s3_email_thread_data.copy()
            email_thread_data["emails"] = (s3_email_thread_data.get("emails") or []) + (inline_email_thread_data.get("emails") or [])
        elif s3_email_thread_data:
            email_thread_data = s3_email_thread_data
        elif inline_email_thread_data:
            email_thread_data = inline_email_thread_data

        email_thread_text_parts = []
        if email_thread_data:
            try:
                email_thread_text_parts.append(_format_email_thread_for_extraction(email_thread_data))
            except ValueError as e:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": "Invalid email_thread format", "message": str(e)})
        if s3_email_thread_text:
            email_thread_text_parts.append(s3_email_thread_text)
        if email_thread and not inline_email_thread_data:
            email_thread_text_parts.append(email_thread)
        email_thread_text = "\n\n".join(email_thread_text_parts)

        # ---------- Classify ----------
        classification = await classify_email_thread(email_thread_text)
        rates_subtype = None
        if classification == "rates":
            # Sub-classify rates into FCL / LCL / Standard Cargo to resolve document_type_id
            rates_subtype = await classify_rates_subtype(email_thread_text)
            document_type_id = get_document_type_id_for_rates_subtype(rates_subtype)
        else:
            document_type_id = get_document_type_id_for_classification(classification)
        if document_type_id is None:
            response = {
                "email_type": classification,
                "extraction_performed": False,
                "message": f"Email thread classified as '{classification}'; no extraction performed (no document_type_id configured).",
            }
            if classification == "rates" and rates_subtype:
                response["rates_subtype"] = rates_subtype
                if rates_subtype == "lcl":
                    response["message"] = "Rates classified as LCL; no document_type_id configured for LCL yet."
            return response

        # ---------- Fetch config from DB (document_type_id already resolved above; schema_name from payload or env) ----------
        try:
            instructions_text, schema_bytes, document_type_meta = get_instructions_schema_and_meta(
                document_type_id,
                schema_name_override=schema_name.strip() if schema_name and schema_name.strip() else None,
            )
        except FileNotFoundError as e:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error": "No AI Document details found",
                    "message": str(e),
                }
            )
        except RuntimeError as e:
            if "pymysql" in str(e).lower():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={"error": "Database not available", "message": "Document type lookup requires database. Install pymysql and set DB_* env vars."}
                )
            raise

        logger.info(
            "email-extractor-auto: using json_schema and instructions from DB: document_type_id=%s, document_type_name=%s",
            document_type_meta.get("document_type_id"),
            document_type_meta.get("document_type_name"),
        )

        # ---------- Extract ----------
        extractor = GenericDocumentExtractor()
        extraction_result = await extractor.extract_from_text(
            text_content=email_thread_text,
            instructions=instructions_text or None,
            json_schema_file_bytes=schema_bytes,
            content_source="email_thread",
        )
        if not isinstance(extraction_result, (dict, list)):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": "Invalid extraction result", "message": "Extraction returned invalid format."}
            )

        usage_metadata = None
        if isinstance(extraction_result, dict):
            extraction_metadata = extraction_result.get("extraction_metadata", {})
            if isinstance(extraction_metadata, dict):
                usage_metadata = extraction_metadata.get("usage_metadata")
            if not usage_metadata:
                usage_metadata = extraction_result.get("usage_metadata")
        model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
        metering = extract_metering_from_provider_response(usage_metadata, provider="google", model=model_name)

        # Clean metering from result if present
        if isinstance(extraction_result, dict):
            if "usage_metadata" in extraction_result:
                extraction_result = {k: v for k, v in extraction_result.items() if k != "usage_metadata"}
            if "extraction_metadata" in extraction_result and isinstance(extraction_result["extraction_metadata"], dict):
                em = extraction_result["extraction_metadata"].copy()
                em.pop("usage_metadata", None)
                extraction_result = {**extraction_result, "extraction_metadata": em}

        step_functions_metering = metering
        step_functions_status_code = 200
        step_functions_message = "Email auto-extraction completed successfully"

        result = {
            "email_type": classification,
            "extraction_performed": True,
            "extracted_data": _make_serializable(extraction_result),
            "metering": metering,
            "document_type": document_type_meta,
        }
        if classification == "rates" and rates_subtype:
            result["rates_subtype"] = rates_subtype
        return result
    except HTTPException as e:
        step_functions_status_code = e.status_code
        step_functions_message = extract_message_from_http_exception(e)
        raise
    except Exception as e:
        logger.exception(f"email-extractor-auto error: {e}")
        step_functions_status_code = 500
        step_functions_message = str(e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Internal server error", "message": str(e)}
        )
    finally:
        if orchestration and orchestration.lower() == "aws":
            logger.info(f"🚀 email-extractor-auto orchestration: AWS Step Functions (extraction_id: {extraction_id}, status_code: {step_functions_status_code})")
            state_machine_arn = step_function_arn
            if not state_machine_arn:
                logger.warning("⚠️ step_function_arn not provided - Step Functions not triggered")
            else:
                try:
                    cleaned_extraction_result = None
                    if extraction_result is not None:
                        if isinstance(extraction_result, dict):
                            cleaned_extraction_result = {k: v for k, v in extraction_result.items() if k not in ("extraction_metadata",)}
                            if "data" in cleaned_extraction_result:
                                cleaned_extraction_result = cleaned_extraction_result["data"]
                        else:
                            cleaned_extraction_result = extraction_result

                    model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
                    if step_functions_metering is None and usage_metadata is not None:
                        step_functions_metering = extract_metering_from_provider_response(usage_metadata, provider="google", model=model_name)

                    sf_input = {
                        "user_input": {
                            "original_request": {
                                "extraction_id": extraction_id,
                                "user_id": user_id,
                                "s3_key": s3_key,
                                "bucket": bucket,
                                "aws_region": aws_region,
                                "aws_access_key_id": aws_access_key_id,
                                "aws_secret_access_key": aws_secret_access_key,
                                "retry_count": retry_count,
                                "instructions": None,
                                "json_schema": None,
                                "orchestration": orchestration,
                                "email_thread": email_thread,
                                "extraction_type": None,
                                "input_source": None,
                                "is_temporary_s3_key": None,
                                "schema_name": schema_name,
                                "context_json": context_json,
                                "content_source": "email_thread"
                            }
                        },
                        "extraction_result": cleaned_extraction_result,
                        "status_code": step_functions_status_code,
                        "message": step_functions_message,
                        "metering": step_functions_metering,
                        "extraction_done": True
                    }

                    _extractor = GenericDocumentExtractor()
                    execution_result = _extractor.trigger_step_functions_execution(
                        state_machine_arn=state_machine_arn,
                        input_data=sf_input,
                        execution_name=extraction_id or f"email-auto-{uuid.uuid4().hex[:8]}",
                        aws_region=aws_region,
                        aws_access_key_id=aws_access_key_id,
                        aws_secret_access_key=aws_secret_access_key
                    )
                    logger.info(f"✅ Step Functions triggered: {execution_result.get('execution_arn')}")
                except Exception as sf_err:
                    logger.error(f"❌ Failed to trigger Step Functions for email-extractor-auto: {sf_err}", exc_info=True)


@app.get("/health")
def health_check():
    try:
        # Check if API key is configured for document extractor
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        api_key_configured = api_key and api_key != "your-api-key-here"
        
        # Check extractor agent
        extractor_available = False
        gemini_client_available = False
        try:
            agent = get_extractor_agent()
            extractor_available = agent is not None
            gemini_client_available = agent.gemini_client is not None if agent else False
        except:
            pass
        
        return {
            "status": "healthy", 
            "timestamp": datetime.now().isoformat(),
            "services": {
                "email_service": "active",
                "freight_service": "active",
                "document_extractor": {
                    "available": extractor_available,
                    "gemini_client_available": gemini_client_available,
                    "api_key_configured": api_key_configured
                }
            }
        }
    except Exception as e:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unhealthy", "error": str(e)}
        )

if __name__ == "__main__":
    
    uvicorn.run(
        app,
        host="0.0.0.0", 
        port=8000,
        reload=False,  
        log_level="info"
    )