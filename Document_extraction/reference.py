"""
Generic Document Extractor - Production Ready

A generic document extraction system that accepts:
1. Document file (any format: PDF, DOCX, XLSX, CSV, JSON, TXT, images)
2. Instructions file (markdown/text file with extraction instructions)
3. JSON Schema file (defines the expected output structure)

This extractor works with ANY document type, not just freight documents.
"""

import json
import os
import time
import io
import asyncio
import requests
import re
from typing import Dict, Any, List, Optional, Tuple, Union
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv

# Load .env from project root (parent directory of freight_fast_api_services)
project_root = Path(__file__).parent.parent.parent
env_path = project_root / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    # Fallback: try current directory and parent directories
    load_dotenv()

# Import core modules
try:
    import google.generativeai as genai
    HAS_GENERATIVE_AI = True
except ImportError:
    HAS_GENERATIVE_AI = False
    genai = None

# Document processing libraries for multi-format support
try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False

try:
    from docx import Document as DocxDocument
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False
    openpyxl = None


class GenericDocumentExtractor:
    """
    Generic Document Extractor - Works with any document type.
    
    Accepts:
    - Document file (any format)
    - Instructions string (markdown/text)
    - JSON Schema file
    
    Returns structured JSON based on the provided schema.
    """
    
    # Configuration constants
    MAX_DOCUMENT_SIZE = 20 * 1024 * 1024  # 20 MB
    MAX_SCHEMA_SIZE = 2 * 1024 * 1024  # 2 MB
    MAX_INSTRUCTIONS_LENGTH = 50000  # 50k characters
    MAX_EXTRACTED_TEXT_LENGTH = 1000000  # 1M characters for extracted text (increased for large Excel files)
    MAX_EXCEL_ROWS = 10000  # Max rows in Excel before truncation
    
    # Model context window limits (input + output combined)
    MODEL_CONTEXT_LIMITS = {
        "gemini-2.0-flash": 1048576,  # 1M tokens total
        "gemini-2.5-pro": 1048576,  # 1M tokens total (updated Dec 2024)
        "gemini-2.5-flash": 1048576,  # 1M tokens total (2.5 flash variant)
        "gemini-2.0-flash-exp": 1048576,  # 1M tokens total (may vary)
        "gemini-2.0-flash-thinking-exp": 1048576,  # 1M tokens total
    }
    
    # Model max output token limits (hard limits regardless of input size)
    # Source: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/
    MODEL_MAX_OUTPUT_TOKENS = {
        "gemini-2.0-flash": 8192,       # 8K max output
        "gemini-2.5-pro": 65536,        # 65K max output (much higher!)
        "gemini-2.5-flash": 8192,       # 8K max output (2.5 flash variant)
        "gemini-2.0-flash-exp": 8192,   # 8K max output (may vary)
        "gemini-2.0-flash-thinking-exp": 8192,  # 8K max output
    }
    
    # Rough token estimation: ~4 characters per token (conservative estimate)
    CHARS_PER_TOKEN = 4
    
    # Image-specific constants
    MAX_IMAGE_DIMENSION = 10000  # Max width or height in pixels
    MIN_IMAGE_SIZE = 100  # Minimum file size in bytes (to detect empty/corrupted)
    SUPPORTED_IMAGE_FORMATS = ['image/png', 'image/jpeg', 'image/jpg', 'image/gif', 'image/webp', 'image/bmp']
    
    def __init__(self):
        """Initialize the generic document extractor."""
        # Initialize Gemini client
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if api_key:
            api_key = api_key.strip()
            if not HAS_GENERATIVE_AI:
                raise RuntimeError("google-generativeai not available - install google-generativeai package")
            genai.configure(api_key=api_key)
            self.gemini_client = genai
        else:
            raise RuntimeError("GOOGLE_API_KEY not set - please configure in .env file")
        
        # Create a dedicated thread pool for parallel Gemini API calls
        # Default ThreadPoolExecutor has only ~5-10 workers, which bottlenecks parallel processing
        from concurrent.futures import ThreadPoolExecutor
        max_workers = int(os.getenv("GEMINI_MAX_CONCURRENT", "50"))
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.logger_init = True  # Track if logger is set up
        
        # Set up logging
        import logging
        self.logger = logging.getLogger(self.__class__.__name__)
        if not logging.getLogger().handlers:
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        
        if self.logger_init:
            self.logger.info(f"🚀 Initialized GenericDocumentExtractor with {max_workers} parallel workers")
    
    def _calculate_max_output_tokens(self, model_name: str, input_text: str, safety_margin: int = 1000) -> int:
        """
        Calculate optimal max_output_tokens based on model limits and input size.
        
        Logic:
        1. Get model's total context window (input + output combined)
        2. Estimate input tokens (~4 chars per token)
        3. Calculate available output = total_context - input_tokens - safety_margin
        4. Cap at model's max output token limit
        5. Ensure minimum of 1000 tokens for output
        
        Args:
            model_name: Name of the Gemini model
            input_text: The input prompt/text (for size estimation)
            safety_margin: Safety buffer to prevent hitting exact limits (default: 1000 tokens)
            
        Returns:
            Optimal max_output_tokens value
        """
        # Get model limits
        total_context = self.MODEL_CONTEXT_LIMITS.get(model_name, 65536)  # Default to 65k if unknown
        max_output_limit = self.MODEL_MAX_OUTPUT_TOKENS.get(model_name, 8192)  # Default to 8k if unknown
        
        # Estimate input tokens (rough: ~4 characters per token)
        input_chars = len(input_text)
        estimated_input_tokens = input_chars // self.CHARS_PER_TOKEN
        
        # Calculate available output tokens
        available_output = total_context - estimated_input_tokens - safety_margin
        
        # Apply constraints:
        # 1. Can't exceed model's max output limit
        # 2. Can't be negative
        # 3. Should have minimum reasonable output (1000 tokens)
        optimal_output = min(available_output, max_output_limit)
        optimal_output = max(optimal_output, 1000)  # Minimum 1000 tokens
        
        self.logger.debug(
            f"📊 Token calculation for {model_name}: "
            f"input={estimated_input_tokens} tokens ({input_chars} chars), "
            f"total_context={total_context}, "
            f"available={available_output}, "
            f"capped_at={optimal_output} (max_limit={max_output_limit})"
        )
        
        return optimal_output
    
    def _estimate_output_tokens_per_row(self, json_schema: Optional[Dict[str, Any]] = None) -> int:
        """
        Estimate how many output tokens each row will generate based on schema complexity.
        
        This is used to determine optimal chunk size to avoid output truncation.
        
        Logic:
        - Count properties in schema
        - Check for nested arrays (surcharges, items, etc.)
        - Estimate multipliers for container types
        - Calculate conservative estimate of tokens per row
        
        Args:
            json_schema: The JSON schema defining output structure
            
        Returns:
            Estimated tokens per row (conservative upper bound)
        """
        if not json_schema:
            return 500  # Default conservative estimate
        
        # Base tokens per record (property names, structure)
        base_tokens = 100
        
        # Count properties and nested structures
        if json_schema.get("type") == "array":
            # Array schema - check items schema
            items_schema = json_schema.get("items", {})
            properties = items_schema.get("properties", {})
        else:
            # Object schema - check root properties
            properties = json_schema.get("properties", {})
        
        # Count top-level properties
        property_count = len(properties)
        tokens_per_property = 20  # Average tokens per property (name + value)
        
        # Check for nested arrays (e.g., job_cost_items, surcharges)
        nested_array_multiplier = 1
        for prop_name, prop_schema in properties.items():
            if isinstance(prop_schema, dict):
                if prop_schema.get("type") == "array":
                    # Found nested array - estimate size
                    nested_items = prop_schema.get("items", {})
                    if isinstance(nested_items, dict):
                        nested_props = len(nested_items.get("properties", {}))
                        # Assume ~5 items in array on average
                        nested_array_multiplier += 5 * nested_props * 15
        
        # Total estimate
        estimated_tokens = base_tokens + (property_count * tokens_per_property) + nested_array_multiplier
        
        # For freight rate sheets, multiply by container types (typically 2-3 per destination)
        # This is domain-specific but important for accurate estimation
        if "container_type" in str(json_schema).lower() or "job_cost_items" in str(json_schema).lower():
            estimated_tokens *= 2.5  # Average 2.5 container types per row
        
        self.logger.debug(
            f"📊 Estimated {int(estimated_tokens)} tokens per row "
            f"(properties={property_count}, nested_multiplier={nested_array_multiplier})"
        )
        
        return int(estimated_tokens)
    
    def _calculate_optimal_chunk_size(
        self,
        json_schema: Optional[Dict[str, Any]] = None,
        model_name: str = "gemini-2.0-flash",
        max_output_tokens: Optional[int] = None,  # FIXED: Use None, then look up from model
        min_chunk_size: int = 3,  # Minimum rows for LLM to understand patterns
        max_chunk_size: int = 25  # OPTIMIZED: Increased to 25 for gemini-2.5-pro (65K tokens can handle much larger chunks)
        ) -> int:
        """
        Calculate optimal chunk size to ensure output fits within token limits.
        
        This solves the problem: "How do we know 8 rows will fit in the output?"
        
        Logic:
        1. Estimate tokens per row based on schema complexity
        2. Calculate: chunk_size = max_output_tokens / tokens_per_row
        3. Apply min/max constraints
        4. Add safety margin (use 80% of calculated size)
        
        Args:
            json_schema: The JSON schema
            model_name: Model being used
            max_output_tokens: Available output tokens (if None, will look up from model_name)
            min_chunk_size: Minimum rows per chunk (default: 3)
            max_chunk_size: Maximum rows per chunk (default: 25)
            
        Returns:
            Optimal chunk size (number of rows)
        """
        # FIXED: If max_output_tokens not provided, look it up from model capabilities
        if max_output_tokens is None:
            max_output_tokens = self.MODEL_MAX_OUTPUT_TOKENS.get(model_name, 8192)
            self.logger.debug(f"📊 Using model's max_output_tokens: {max_output_tokens} for {model_name}")
        
        # Estimate tokens per row
        tokens_per_row = self._estimate_output_tokens_per_row(json_schema)
        
        # Calculate how many rows fit in available output
        # Use adaptive safety margin based on schema complexity (OPTIMIZED):
        # - Simple schemas (< 1000 tokens/row): 85% margin (increased from 80%)
        # - Complex schemas (1000-2500 tokens/row): 75% margin (increased from 70%)
        # - Very complex schemas (> 2500 tokens/row): 65% margin (increased from 60%)
        if tokens_per_row < 1000:
            safety_factor = 0.85
        elif tokens_per_row < 2500:
            safety_factor = 0.75
        else:
            safety_factor = 0.65
            
        safe_output_tokens = int(max_output_tokens * safety_factor)
        calculated_chunk_size = safe_output_tokens // tokens_per_row
        
        # Apply constraints
        optimal_chunk_size = max(min_chunk_size, min(calculated_chunk_size, max_chunk_size))
        
        self.logger.info(
            f"📊 Calculated optimal chunk_size: {optimal_chunk_size} rows "
            f"(tokens_per_row={tokens_per_row}, max_output={max_output_tokens}, "
            f"safety_factor={safety_factor:.0%}, safe_output={safe_output_tokens})"
        )
        
        # Warn if chunk size is very small (indicates complex schema)
        if optimal_chunk_size <= min_chunk_size:
            self.logger.warning(
                f"⚠️ Chunk size limited to minimum ({min_chunk_size} rows). "
                f"Schema is very complex ({tokens_per_row} tokens/row). "
                f"Consider simplifying schema or using model with higher output limits."
            )
        
        return optimal_chunk_size

    def _parse_step_functions_arn(self, arn: str) -> Tuple[str, str]:
        """
        Parse Step Functions State Machine ARN to extract region and state machine name.
        
        Supports ARN format:
        - arn:aws:states:region:account-id:stateMachine:state-machine-name
        
        Args:
            arn: Step Functions State Machine ARN string
            
        Returns:
            Tuple of (region, state_machine_name)
            
        Raises:
            ValueError: If ARN format is invalid
        """
        if not arn or not arn.strip():
            raise ValueError("Step Functions ARN cannot be empty")
        
        arn = arn.strip()
        
        if not arn.startswith('arn:aws:states'):
            raise ValueError(f"Invalid Step Functions ARN format - must start with 'arn:aws:states': {arn}")
        
        # Parse ARN: arn:aws:states:region:account-id:stateMachine:name
        parts = arn.split(':')
        
        if len(parts) < 7:
            raise ValueError(
                f"Invalid Step Functions ARN format - insufficient parts "
                f"(expected at least 7, got {len(parts)}): {arn}"
            )
        
        if parts[5] != 'stateMachine':
            raise ValueError(
                f"Invalid Step Functions ARN - expected 'stateMachine' as resource type, got '{parts[5]}': {arn}"
            )
        
        region = parts[3]
        state_machine_name = parts[6]
        
        if not region:
            raise ValueError(f"Invalid Step Functions ARN - region is empty: {arn}")
        
        if not state_machine_name:
            raise ValueError(f"Invalid Step Functions ARN - state machine name is empty: {arn}")
        
        return region, state_machine_name
    
    def trigger_step_functions_execution(
        self,
        state_machine_arn: str,
        input_data: Dict[str, Any],
        execution_name: Optional[str] = None,
        aws_region: Optional[str] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None
        ) -> Dict[str, Any]:
        """
        Trigger/Start a Step Functions state machine execution.
        
        Args:
            state_machine_arn: Step Functions State Machine ARN
            input_data: Input data to pass to the state machine (will be JSON serialized)
            execution_name: Optional execution name (auto-generated if not provided)
            aws_region: AWS region (overrides ARN region if provided)
            aws_access_key_id: AWS access key ID (optional, uses default credentials if not provided)
            aws_secret_access_key: AWS secret access key (optional, uses default credentials if not provided)
            
        Returns:
            Dictionary with execution details:
            {
                "execution_arn": str,
                "execution_name": str,
                "start_date": str (ISO format),
                "state_machine_arn": str,
                "region": str
            }
            
        Raises:
            ValueError: If ARN format is invalid or input data cannot be serialized
            RuntimeError: If execution fails to start
        """
        try:
            import boto3
            import json
            from botocore.exceptions import ClientError, BotoCoreError
        except ImportError:
            raise RuntimeError(
                "boto3 is required for Step Functions integration. Install with: pip install boto3"
            )
        
        # Parse ARN to get region and state machine name
        try:
            parsed_region, state_machine_name = self._parse_step_functions_arn(state_machine_arn)
        except ValueError as e:
            raise ValueError(f"Invalid Step Functions ARN: {e}") from e
        
        # Use provided region or parsed region from ARN
        final_region = aws_region or parsed_region
        
        self.logger.info(
            f"🚀 Triggering Step Functions execution: {state_machine_name} "
            f"(region: {final_region}, ARN: {state_machine_arn})"
        )
        
        # Create Step Functions client
        try:
            if aws_access_key_id and aws_secret_access_key:
                stepfunctions_client = boto3.client(
                    "stepfunctions",
                    region_name=final_region,
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key
                )
            elif final_region:
                stepfunctions_client = boto3.client("stepfunctions", region_name=final_region)
            else:
                stepfunctions_client = boto3.client("stepfunctions")
        except Exception as e:
            raise RuntimeError(f"Failed to create Step Functions client: {e}") from e
        
        # Serialize input data to JSON
        try:
            input_json = json.dumps(input_data)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Failed to serialize input data to JSON: {e}") from e
        
        # Generate execution name if not provided
        if not execution_name:
            import uuid
            from datetime import datetime
            timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
            execution_name = f"document-extraction-{timestamp}-{uuid.uuid4().hex[:8]}"
        
        # Start execution
        try:
            self.logger.info(f"📤 Starting execution '{execution_name}' with input: {input_json[:200]}...")
            
            response = stepfunctions_client.start_execution(
                stateMachineArn=state_machine_arn,
                name=execution_name,
                input=input_json
            )
            
            execution_arn = response.get("executionArn")
            start_date = response.get("startDate")
            
            self.logger.info(
                f"✅ Step Functions execution started successfully: {execution_arn}"
            )
            
            return {
                "execution_arn": execution_arn,
                "execution_name": execution_name,
                "start_date": start_date.isoformat() if start_date else None,
                "state_machine_arn": state_machine_arn,
                "region": final_region,
                "input_data": input_data  # Include original input for reference
            }
            
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "Unknown")
            error_message = e.response.get("Error", {}).get("Message", str(e))
            
            if error_code == "ExecutionAlreadyExists":
                raise ValueError(
                    f"Execution with name '{execution_name}' already exists. "
                    "Provide a unique execution_name or wait for the existing execution to complete."
                ) from e
            elif error_code == "StateMachineDoesNotExist":
                raise ValueError(
                    f"State machine not found: {state_machine_arn}. "
                    "Check that the ARN is correct and you have permissions to access it."
                ) from e
            elif error_code == "InvalidArn":
                raise ValueError(f"Invalid state machine ARN: {state_machine_arn}") from e
            else:
                raise RuntimeError(
                    f"Failed to start Step Functions execution: {error_code} - {error_message}"
                ) from e
                
        except BotoCoreError as e:
            raise RuntimeError(f"AWS service error while starting execution: {e}") from e
        except Exception as e:
            raise RuntimeError(f"Unexpected error while starting Step Functions execution: {e}") from e
    
    def download_document(
        self,
        document_url: Optional[str] = None,
        s3_key: Optional[str] = None,
        bucket: Optional[str] = None,
        aws_region: Optional[str] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None
    ) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
        """
        Download document from S3 key, HTTP URL, or S3 URL.
        
        Priority:
        1. If s3_key is provided, download from S3 using s3_utils
        2. If document_url is provided, download from HTTP/S3 URL
        3. Otherwise return None
        
        Args:
            document_url: HTTP URL or S3 URL of the document
            s3_key: S3 object key (requires bucket or IMAGE_UPLOAD_BUCKET env var)
            bucket: Optional S3 bucket name (uses IMAGE_UPLOAD_BUCKET env var if not provided)
            aws_region: AWS region (uses AWS_REGION env var if not provided)
            aws_access_key_id: AWS access key ID (optional, uses default credentials if not provided)
            aws_secret_access_key: AWS secret access key (optional, uses default credentials if not provided)
            
        Returns:
            (document_bytes, mime_type, filename) or (None, None, None) on error
        """
        # Priority 1: Download from S3 using key
        if s3_key:
            try:
                self.logger.info(f"📥 Downloading document from S3: {s3_key}")
                
                # Import s3_utils (handle import error gracefully)
                try:
                    # Import from parent directory (s3_utils is in freight_fast_api_services/)
                    import sys
                    from pathlib import Path
                    parent_dir = Path(__file__).parent.parent
                    if str(parent_dir) not in sys.path:
                        sys.path.insert(0, str(parent_dir))
                    from s3_utils import download_s3_object
                except ImportError:
                    self.logger.error("❌ s3_utils module not available - cannot download from S3")
                    return None, None, None
                
                s3_object = download_s3_object(
                    key=s3_key,
                    bucket=bucket,
                    region=aws_region,
                    aws_access_key_id=aws_access_key_id,
                    aws_secret_access_key=aws_secret_access_key,
                    use_env_fallback=False  # Don't use env vars, only use provided parameters
                )
                
                document_bytes = s3_object["bytes"]
                mime_type = s3_object.get("content_type", "application/octet-stream")
                filename = s3_object.get("filename", s3_key.split("/")[-1])
                
                self.logger.info(
                    f"✅ Downloaded document from S3: {filename} ({len(document_bytes)} bytes, {mime_type})"
                )
                
                return document_bytes, mime_type, filename
                
            except Exception as e:
                self.logger.error(f"❌ Failed to download document from S3: {e}")
                return None, None, None
        
        # Priority 2: Download from HTTP/S3 URL
        if document_url:
            try:
                self.logger.info(f"📥 Downloading document from URL: {document_url}")
                
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                }
                
                response = requests.get(document_url, headers=headers, timeout=30)
                response.raise_for_status()
                
                content_type = response.headers.get("Content-Type", "application/octet-stream")
                mime_type = content_type.split(";")[0].strip()
                
                # Extract filename from URL
                filename = document_url.split("/")[-1].split("?")[0]
                if not filename or "." not in filename:
                    # Try to infer from content type
                    if "pdf" in mime_type:
                        filename = "document.pdf"
                    elif "wordprocessingml" in mime_type or "msword" in mime_type:
                        filename = "document.docx"
                    elif "spreadsheetml" in mime_type or "ms-excel" in mime_type:
                        filename = "document.xlsx"
                    elif "json" in mime_type:
                        filename = "document.json"
                    elif "text" in mime_type:
                        filename = "document.txt"
                    elif "png" in mime_type:
                        filename = "document.png"
                    elif "jpeg" in mime_type or "jpg" in mime_type:
                        filename = "document.jpg"
                    else:
                        filename = "document"
                
                document_bytes = response.content
                self.logger.info(
                    f"✅ Downloaded document: {filename} ({len(document_bytes)} bytes, {mime_type})"
                )
                
                return document_bytes, mime_type, filename
                
            except Exception as e:
                self.logger.error(f"❌ Failed to download document from URL: {e}")
                return None, None, None
        
        # No source provided
        return None, None, None
    
    def _load_json_schema(self, schema_file_bytes: bytes) -> Dict[str, Any]:
        """
        Load and parse JSON schema from file bytes with validation.
        
        Args:
            schema_file_bytes: JSON schema file content as bytes
            
        Returns:
            Parsed JSON schema dictionary
            
        Raises:
            ValueError: If schema is invalid, too large, or malformed
        """
        # Check file size
        if len(schema_file_bytes) > self.MAX_SCHEMA_SIZE:
            raise ValueError(
                f"JSON schema file too large: {len(schema_file_bytes)} bytes. "
                f"Maximum size is {self.MAX_SCHEMA_SIZE} bytes ({self.MAX_SCHEMA_SIZE // 1024 // 1024} MB)"
            )
        
        if len(schema_file_bytes) == 0:
            raise ValueError("JSON schema file is empty")
        
        try:
            schema_text = schema_file_bytes.decode('utf-8')
        except UnicodeDecodeError as e:
            raise ValueError(f"JSON schema file is not valid UTF-8 text: {e}")
        
        try:
            schema = json.loads(schema_text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON schema file - not valid JSON: {e}")
        
        # Validate schema structure
        if not isinstance(schema, dict):
            raise ValueError(
                f"JSON schema must be an object/dictionary, got {type(schema).__name__}"
            )
        
        # Check if schema has properties (basic validation)
        if "properties" not in schema and "type" not in schema:
            # Allow schemas without properties if they have type, but warn
            if "type" in schema and schema.get("type") != "object":
                self.logger.warning("Schema does not have 'properties' - may not be a standard JSON Schema")
        
        return schema
    
    def _load_instructions(self, instructions: Optional[str]) -> Optional[str]:
        """
        Load and validate instructions from string (optional).
        
        Args:
            instructions: Instructions text as string (can be None)
            
        Returns:
            Instructions text as string (validated and trimmed) or None if not provided
            
        Raises:
            ValueError: If instructions are too long or invalid
        """
        if not instructions:
            return None
        
        instructions = instructions.strip()
        
        if not instructions:
            return None  # Empty string treated as missing
        
        # Check for maximum length
        if len(instructions) > self.MAX_INSTRUCTIONS_LENGTH:
            raise ValueError(
                f"Instructions too long: {len(instructions)} characters. "
                f"Maximum length is {self.MAX_INSTRUCTIONS_LENGTH} characters "
                f"({self.MAX_INSTRUCTIONS_LENGTH // 1000}k chars)"
            )
        
        # Check for overly vague instructions (warning only, not error)
        vague_patterns = [
            "extract everything",
            "get all data",
            "extract all",
            "get everything",
            "all information"
        ]
        instructions_lower = instructions.lower()
        if any(pattern in instructions_lower for pattern in vague_patterns):
            if len(instructions) < 50:  # Only flag if very short
                self.logger.warning(
                    "Instructions may be too vague - extraction quality may be poor"
                )
        
        return instructions
    
    def _get_default_instructions(self) -> str:
        """
        Get default instructions when none are provided.
        
        Returns:
            Default extraction instructions
        """
        return """Extract all relevant information from this document and return it in a structured format.

            Focus on:
            - Key identifiers (numbers, references, IDs)
            - Dates and timestamps
            - Names and addresses
            - Financial amounts and currencies
            - Important text and descriptions
            - Tables and structured data

            Be thorough and extract all visible information."""
    
    def _validate_image_file(
        self,
        file_bytes: bytes,
        mime_type: str,
        filename: str
        ) -> None:
        """
        Validate image file before processing.
        
        Args:
            file_bytes: Image file content as bytes
            mime_type: MIME type of the image
            filename: Original filename
            
        Raises:
            ValueError: If image is invalid, corrupted, or unsupported
        """
        # Check file size
        if len(file_bytes) < self.MIN_IMAGE_SIZE:
            raise ValueError(
                f"Image file is too small ({len(file_bytes)} bytes). "
                "The file may be corrupted or empty."
            )
        
        # Check if format is supported
        if mime_type not in self.SUPPORTED_IMAGE_FORMATS:
            # Try to infer from filename
            filename_lower = filename.lower()
            if any(filename_lower.endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp']):
                self.logger.warning(
                    f"Image MIME type '{mime_type}' not in supported list, but extension suggests valid image. "
                    "Proceeding with caution."
                )
            else:
                raise ValueError(
                    f"Unsupported image format: {mime_type}. "
                    f"Supported formats: {', '.join(self.SUPPORTED_IMAGE_FORMATS)}"
                )
        
        # Try to validate image using Pillow if available
        try:
            from PIL import Image
            try:
                img = Image.open(io.BytesIO(file_bytes))
                
                # Check image dimensions
                width, height = img.size
                if width > self.MAX_IMAGE_DIMENSION or height > self.MAX_IMAGE_DIMENSION:
                    raise ValueError(
                        f"Image dimensions too large: {width}x{height} pixels. "
                        f"Maximum dimension is {self.MAX_IMAGE_DIMENSION} pixels. "
                        "Please resize the image before uploading."
                    )
                
                # Check if image is too small (likely low quality)
                if width < 50 or height < 50:
                    self.logger.warning(
                        f"Image is very small ({width}x{height} pixels). "
                        "Extraction quality may be poor."
                    )
                
                # Verify image is valid by attempting to load it
                img.verify()
                
            except Exception as e:
                error_msg = str(e).lower()
                if "cannot identify" in error_msg or "truncated" in error_msg or "corrupt" in error_msg:
                    raise ValueError(
                        f"Image file appears to be corrupted or invalid: {e}"
                    ) from e
                elif "cannot open" in error_msg:
                    raise ValueError(
                        f"Image file cannot be opened. The file may be corrupted or in an unsupported format: {e}"
                    ) from e
                else:
                    # Re-raise other PIL errors
                    raise ValueError(
                        f"Failed to validate image file: {e}"
                    ) from e
                    
        except ImportError:
            # Pillow not available - skip detailed validation
            self.logger.warning(
                "Pillow (PIL) not available - skipping detailed image validation. "
                "Install with: pip install Pillow"
            )
            # Basic validation: check file header for common image formats
            if len(file_bytes) >= 4:
                # Check PNG signature
                if file_bytes[:4] == b'\x89PNG':
                    return
                # Check JPEG signature
                if file_bytes[:2] == b'\xff\xd8':
                    return
                # Check GIF signature
                if file_bytes[:3] == b'GIF':
                    return
                # Check WebP signature
                if file_bytes[:4] == b'RIFF' and b'WEBP' in file_bytes[:12]:
                    return
                # Check BMP signature
                if file_bytes[:2] == b'BM':
                    return
                
                # If we can't identify the format but MIME type says it's an image, proceed
                # (Gemini Vision API will handle validation)
                if mime_type.startswith('image/'):
                    self.logger.warning(
                        f"Could not verify image file signature, but MIME type is {mime_type}. "
                        "Proceeding - Gemini Vision API will validate."
                    )
                    return
                
                # If we get here and it's supposed to be an image, warn
                if mime_type.startswith('image/'):
                    self.logger.warning(
                        "Image file signature not recognized, but MIME type indicates image. "
                        "Proceeding with caution."
                    )
    
    def _extract_document_root_key(self, json_schema: Dict[str, Any]) -> Optional[str]:
        """
        Extract the document root key from JSON Schema.
        
        This method looks for a nested structure where one property contains
        the main data structure. If all properties are at the root level,
        returns None (indicating data should be at root level).
        
        Args:
            json_schema: JSON schema dictionary
            
        Returns:
            Root key name if nested structure found, None if properties are at root level
            
        Raises:
            ValueError: If schema structure is invalid
        """
        # Handle different schema structures
        schema_type = json_schema.get("type")
        
        # If schema type is array, it's invalid
        if schema_type == "array":
            raise ValueError(
                "JSON schema root cannot be an array. "
                "Schema must have a root object with properties."
            )
        
        if schema_type and schema_type != "object":
            raise ValueError(
                f"JSON schema root type must be 'object', got '{schema_type}'. "
                "Schema must define an object structure with properties."
            )
        
        # Get root properties
        root_properties = json_schema.get("properties", {})
        
        if not root_properties:
            # No properties - return None
            return None
        
        # Check if there's a single property that looks like a data container
        # (i.e., an object with multiple nested properties, suggesting it's the main data structure)
        root_keys = list(root_properties.keys())
        
        # If there are many properties at root level, they're all at root - no nested key
        # Typically, if there are 3+ properties at root, they're all root-level
        if len(root_keys) >= 3:
            return None
        
        # If there's only 1-2 properties, check if one is clearly a data container
        # Look for a property that is an object with its own properties (nested structure)
        for key in root_keys:
            prop_schema = root_properties.get(key, {})
            prop_type = prop_schema.get("type")
            prop_properties = prop_schema.get("properties", {})
            
            # If this property is an object with multiple nested properties, it's likely the data container
            if prop_type == "object" and len(prop_properties) > 2:
                return key
        
        # No clear nested structure found - properties are at root level
        return None
    
    def _build_extraction_prompt(
        self,
        json_schema: Optional[Dict[str, Any]] = None,
        instructions: Optional[str] = None,
        root_key: Optional[str] = None
    ) -> str:
        """
        Build extraction prompt from JSON schema and instructions.
        
        Args:
            json_schema: JSON schema dictionary (optional)
            instructions: Custom instructions text (optional)
            root_key: Root key name from schema (optional)
            
        Returns:
            Formatted prompt string
        """
        # Use default instructions if not provided
        if not instructions:
            instructions = self._get_default_instructions()
        
        # If schema is provided, build structured extraction prompt
        if json_schema:
            schema_description = json.dumps(json_schema, indent=2)
            
            # Check if schema is an array type
            schema_type = json_schema.get("type")
            is_array_schema = schema_type == "array"
            
            # Check if schema has properties at root level
            root_properties = json_schema.get("properties", {})
            has_root_properties = bool(root_properties)
            
            # Determine output format based on schema structure
            if is_array_schema:
                # Array schema - return direct array
                items_schema = json_schema.get("items", {})
                items_props = items_schema.get("properties", {})
                props_list = ", ".join([f'"{prop}"' for prop in items_props.keys()]) if items_props else "all fields"
                
                output_format_instruction = f"""Return ONLY a valid JSON ARRAY that EXACTLY matches the JSON schema structure.

The JSON schema defines an array of objects. Each object in the array must include ALL of the following properties:
{props_list}

Return a DIRECT ARRAY (not wrapped in any object):
```json
[
  {{
    // First object with ALL required properties
  }},
  {{
    // Second object with ALL required properties
  }}
]
```

CRITICAL REQUIREMENTS:
- Return a DIRECT JSON ARRAY (starts with [ and ends with ])
- Do NOT wrap in {{"rows": [...]}} or any other object
- Each array element must match the schema's "items" structure exactly
- Include ALL properties from the schema in each object
- Use the exact property names from the schema
- Follow the nested structure as defined in the schema
- Do NOT omit any properties - if data is missing, use null, empty arrays [], or empty objects {{}} as appropriate
- Extract data from ALL rows/sections of the document as specified in the instructions"""
            elif has_root_properties and not root_key:
                # Schema has root-level properties - return data at root level matching schema
                # List all top-level properties for clarity
                top_level_props = list(root_properties.keys())
                props_list = ", ".join([f'"{prop}"' for prop in top_level_props])
                
                output_format_instruction = f"""Return ONLY valid JSON that EXACTLY matches the JSON schema structure provided above.

The JSON schema defines properties at the root level. You MUST include ALL of the following top-level properties in your response:
{props_list}

Return all extracted data at the root level, matching the schema structure exactly.

Example structure (match your schema):
```json
{{
  "document_type": "value_from_schema_enum_or_detected_type",
  // Include ALL properties from schema at root level
  // Each property should match its schema definition (object, array, string, number, etc.)
}}
```

CRITICAL REQUIREMENTS: 
- Return data at the ROOT level matching the schema structure
- Include ALL {len(top_level_props)} top-level properties defined in the schema: {props_list}
- Use the exact property names from the schema
- Follow the nested structure as defined in the schema
- Do NOT omit any top-level properties - if data is missing, use null, empty arrays [], or empty objects {{}} as appropriate
- Extract data from ALL sheets/sections of the document as specified in the instructions"""
            else:
                # Use root key wrapper (for nested schemas)
                output_format_instruction = f"""Return ONLY valid JSON in this exact format:
```json
{{
  "document_type": "specific_document_type_name",
  "confidence": 0.95,
  "extraction_metadata": {{
    "processing_method": "gemini_vision",
    "pages_analyzed": 1
  }},
  "{root_key or 'data'}": {{
    // Extract all fields according to the schema structure
    // Follow the exact nested structure from the schema
    // Use correct data types (string, number, boolean, array, object)
    // Use empty string "" for missing string fields
    // Use 0 for missing number fields
    // Use [] for missing array fields
    // Use null for missing optional fields
  }},
  "missing_fields": [],
  "validation_errors": []
}}```"""
            
            prompt = f"""You are a document extraction agent. You can extract data from documents in ANY format - PDF, DOCX, XLSX, CSV, JSON, TXT, images (PNG, JPEG, GIF, WebP, BMP), and more. Your task is to extract structured data from the provided document according to the JSON schema and instructions.

## CRITICAL OUTPUT FORMAT:
{'Return a DIRECT JSON ARRAY (starts with [ and ends with ]). Do NOT wrap in any object like {"rows": [...]}.' if is_array_schema else 'Return JSON matching the schema structure exactly.'}

## Instructions:
{instructions}

## JSON Schema:
```json
{schema_description}
```

## Your Task:

1. Analyze the provided document carefully - read through ALL sheets/sections
2. **Identify the document type** by examining:
   - Document title, headers, or labels
   - Document structure and layout
   - Key fields and content patterns
   - Document type indicators visible in the document
3. **IMPORTANT**: If the document type you detect does NOT match the expected document type from the instructions or schema, you should:
   - Still identify the actual document type correctly
   - Attempt to extract fields according to the schema, but use empty values for fields that don't exist in the document
   - Set a lower confidence score to indicate the mismatch
4. **Extract ALL sections and fields** according to the JSON schema structure:
   - Extract data from ALL sheets/sections mentioned in the instructions
   - Map each sheet/section to its corresponding schema property
   - Include ALL top-level properties from the schema in your response
   - Do NOT skip any sections - if a section exists in the document, extract it
   - **CRITICAL**: After extracting metadata, you MUST continue and extract ALL other sections (export_tariff_destination_wise, egypt_acid_regulation, cargo_declaration_letter, dpw_circular)
   - **DO NOT STOP** after extracting only metadata - the response must be complete with all sections
5. Return ONLY valid JSON that conforms to the schema - the response must include ALL properties defined in the schema
   - **VERIFY**: Before finishing, check that your JSON includes ALL top-level properties from the schema
   - **COMPLETE RESPONSE**: Even if the response is long, you must include all sections - do not truncate or omit any sections

## Output Format:

{output_format_instruction}

## Document Type Guidelines:

- **document_type**: A clear, specific string identifying the document type
  - Use lowercase with underscores for multi-word types (e.g., "multi_word_type" not "Multi Word Type")
  - Be specific and descriptive based on the actual document content
  - If uncertain, use the most likely type based on document content and structure
  - Do NOT leave empty - always provide a document type identification

## Critical Guidelines:

1. **Extract ALL sections** - The document may contain multiple sheets/sections. Extract data from ALL of them and map to corresponding schema properties. Do NOT skip any sections.
2. **Follow the exact schema structure** - Match the nested object hierarchy precisely
3. **Include ALL top-level properties** - Every top-level property in the schema must appear in your response, even if some fields are null or empty
4. **Data types**:
   - Strings: Use string values or "" for empty
   - Numbers: Use actual numbers (0, 123.45), NOT strings
   - Booleans: Use true/false, NOT strings
   - Arrays: Always use JSON arrays [], even if empty
   - Dates: ISO 8601 format (YYYY-MM-DD) if specified in schema
5. **Required fields**: Must be extracted (use empty string "" if not found, but include the field)
6. **Optional fields**: Can be omitted or set to null/""/0/[] depending on type
7. **Schema patterns**: Follow any pattern constraints specified in the schema (e.g., regex patterns)
8. **Enum values**: Use only enum values if specified in the schema

## Important:
- Extract ALL fields and ALL sections specified in the schema structure
- The response must be complete - include ALL top-level properties from the schema
- Be precise - accuracy is critical
- Validate data types match schema requirements
- Return ONLY valid JSON (no markdown, no explanations, just JSON)
"""
        else:
            # No schema provided - return document description/summary
            prompt = f"""You are a document extraction agent. You can extract data from documents in ANY format - PDF, DOCX, XLSX, CSV, JSON, TXT, images (PNG, JPEG, GIF, WebP, BMP), and more. Your task is to analyze the provided document and return a comprehensive description and summary.

## Instructions:
{instructions}

## Your Task:

1. Analyze the provided document carefully
2. **Identify the document type** by examining:
   - Document title, headers, or labels visible in the document
   - Document structure, layout, and formatting patterns
   - Key fields and content that indicate document purpose
   - Any explicit document type indicators in the content
3. Extract key information and provide a detailed description
4. Summarize the main content and important details

## Output Format:

Return ONLY valid JSON in this exact format:
```json
{{
  "document_type": "specific_document_type_name",
  "confidence": 0.95,
  "extraction_metadata": {{
    "processing_method": "gemini_vision",
    "pages_analyzed": 1
  }},
  "description": {{
    "title": "Document title or heading",
    "summary": "Brief summary of the document content",
    "key_information": {{
      "dates": ["list of dates found"],
      "numbers": ["list of important numbers/IDs"],
      "names": ["list of names/entities"],
      "amounts": ["list of financial amounts"],
      "addresses": ["list of addresses"],
      "other": "any other important information"
    }},
    "content_structure": "Description of document layout and structure",
    "main_topics": ["list of main topics or sections"],
    "important_details": "Detailed description of important information found"
  }},
  "raw_text_summary": "A comprehensive text summary of the document content"
}}
```

## Document Type Guidelines:

- **document_type**: A clear, specific string identifying the document type
  - Use lowercase with underscores for multi-word types (e.g., "multi_word_type" not "Multi Word Type")
  - Be specific and descriptive based on the actual document content
  - Look for explicit labels or titles in the document that indicate the document type
  - If uncertain, use the most likely type based on document content and structure
  - Do NOT leave empty - always provide a document type identification

## Guidelines:

1. **Be thorough** - Extract all visible information
2. **Be accurate** - Ensure all extracted data is correct
3. **Be descriptive** - Provide detailed descriptions and summaries
4. **Identify document type** - Classify the document appropriately based on visible content and structure
5. **Extract key information** - Focus on dates, numbers, names, amounts, addresses
6. **Structure the output** - Organize information logically

## Important:
- Return ONLY valid JSON (no markdown, no explanations, just JSON)
- Provide comprehensive descriptions and summaries
- Include all relevant information found in the document
"""
        
        return prompt
    
    async def _extract_with_vision(
        self,
        file_info: Dict[str, Any],
        json_schema: Optional[Dict[str, Any]] = None,
        instructions: Optional[str] = None,
        root_key: Optional[str] = None
        ) -> Dict[str, Any]:
        """
        Extract using Gemini Vision API.
        
        Args:
            file_info: File information with gemini_file_uri or file_bytes
            json_schema: JSON schema dictionary (optional)
            instructions: Custom instructions text (optional)
            root_key: Root key name from schema (optional)
            
        Returns:
            Extraction result dictionary (structured if schema provided, description if not)
        """
        file_uri = file_info.get("gemini_file_uri")
        file_bytes = file_info.get("file_bytes")
        mime_type = file_info.get("mime_type", "application/pdf")
        filename = file_info.get("filename", "document")
        
        # Build extraction prompt
        prompt = self._build_extraction_prompt(json_schema, instructions, root_key)
        
        # Create document part for google-generativeai
        if file_uri:
            self.logger.info(f"📎 Using Gemini File URI: {file_uri}")
            try:
                # For google-generativeai, get the file object from the URI
                # Try to get file by name (if URI contains file name)
                try:
                    file_name = file_uri.split('/')[-1] if '/' in file_uri else file_uri
                    uploaded_file = self.gemini_client.get_file(file_name)
                    document_part = uploaded_file
                except Exception:
                    # If that fails, the file_uri might be a file object already
                    # or we need to use it differently - try as-is
                    document_part = file_uri
            except Exception as e:
                error_str = str(e).lower()
                if "file" in error_str and ("not found" in error_str or "invalid" in error_str):
                    raise ValueError(
                        f"Gemini File URI is invalid or file not found: {e}"
                    ) from e
                raise
        elif file_bytes:
            self.logger.info(f"📄 Using file bytes: {len(file_bytes)} bytes")
            try:
                # For google-generativeai, create inline data from bytes
                import base64
                document_part = {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(file_bytes).decode('utf-8')
                    }
                }
            except Exception as e:
                error_str = str(e).lower()
                if "corrupt" in error_str or "invalid" in error_str or "cannot" in error_str:
                    raise ValueError(
                        f"File appears to be corrupted or invalid: {e}"
                    ) from e
                raise
        else:
            raise ValueError("Neither gemini_file_uri nor file_bytes provided")
        
        self.logger.info(f"🔍 Analyzing document with Vision API: {filename} ({mime_type})")
        
        # Use configured model - default to gemini-2.0-flash which works with v1beta API
        # Note: gemini-1.5-flash is NOT available in v1beta API
        model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
        
        # Fallback models if the requested one fails (in order of preference)
        fallback_models = ["gemini-2.0-flash", "gemini-2.5-pro", "gemini-2.0-flash-exp"]
        
        # Log if complex schema detected (user can manually set a different model if needed)
        if json_schema:
            schema_str = json.dumps(json_schema)
            schema_size = len(schema_str)
            is_array_schema = json_schema.get("type") == "array"
            has_many_properties = len(json_schema.get("properties", {})) > 3

            if is_array_schema or ("rows" in schema_str and "array" in schema_str) or has_many_properties:
                self.logger.warning(f"⚠️ Complex schema detected (type: {json_schema.get('type')}, size: {schema_size} chars)")
                self.logger.warning(f"⚠️ For large datasets (100+ items), consider chunking or using batch processing")
                self.logger.warning(f"⚠️ Current model: {model_name} (output limits may still cause truncation)")
        
        # Calculate optimal max_output_tokens based on model limits and input size
        # For vision API, estimate input from prompt + image metadata
        user_override = os.getenv("GEMINI_MAX_OUTPUT_TOKENS")
        if user_override:
            max_output_tokens = int(user_override)
            self.logger.info(f"⚙️ Using user-specified max_output_tokens: {max_output_tokens}")
        else:
            # Estimate input: prompt text + image (rough estimate: large images = more tokens)
            estimated_input = len(prompt) // self.CHARS_PER_TOKEN + 1000  # Add 1k for image
            max_output_tokens = self._calculate_max_output_tokens(model_name, prompt, safety_margin=500)
        
        generation_config = {
            "max_output_tokens": max_output_tokens,
            "temperature": 0.0,  # OPTIMIZED: 0.0 for fastest, most deterministic output (was 0.1)
        }
        self.logger.info(f"⚙️ Generation config: max_output_tokens={max_output_tokens}, temperature=0.0")
        
        # Configure safety settings to be less restrictive for business data
        safety_settings = {
            "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
            "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
            "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE",
        }
        
        try:
            model = self.gemini_client.GenerativeModel(
                model_name, 
                generation_config=generation_config,
                safety_settings=safety_settings
            )
            # Build contents list for google-generativeai
            contents = [document_part, prompt]
            # Run blocking Gemini call in dedicated thread pool for true async with timeout
            loop = asyncio.get_event_loop()
            gemini_timeout = int(os.getenv("GEMINI_API_TIMEOUT", "300"))  # 5 minutes default
            try:
                response = await asyncio.wait_for(
                    loop.run_in_executor(self.executor, model.generate_content, contents),
                    timeout=gemini_timeout
                )
            except asyncio.TimeoutError:
                raise RuntimeError(
                    f"Gemini API call timed out after {gemini_timeout} seconds ({gemini_timeout//60} minutes). "
                    f"This may indicate network issues, rate limiting, or API overload. "
                    f"Increase timeout with GEMINI_API_TIMEOUT environment variable or check your network/API key."
                )
            
            # Check for safety blocking
            if not response.parts:
                finish_reason = response.candidates[0].finish_reason if response.candidates else None
                self.logger.error(f"❌ Response blocked by safety filters (finish_reason={finish_reason})")
                if finish_reason == 2:  # SAFETY
                    raise ValueError("Content was blocked by Gemini safety filters. This may be due to the prompt or data content.")
                raise ValueError(f"No content in response (finish_reason={finish_reason})")
            
            # Parse JSON response
            response_text = response.text
            extraction_result = self._parse_json_response(response_text, root_key)
            
            # Extract usage_metadata from response and add to extraction_result
            if hasattr(response, 'usage_metadata'):
                usage_metadata = response.usage_metadata
                # Store in extraction_metadata if it exists, otherwise at top level
                if isinstance(extraction_result, dict):
                    if "extraction_metadata" not in extraction_result:
                        extraction_result["extraction_metadata"] = {}
                    extraction_result["extraction_metadata"]["usage_metadata"] = usage_metadata
                    # Also store at top level for easy access
                    extraction_result["usage_metadata"] = usage_metadata
                    self.logger.debug(f"📊 Extracted usage_metadata from Gemini response")
            
            return extraction_result
            
        except Exception as model_error:
            # Try model error handling with fallback (DRY)
            fallback_result = self._handle_model_error_with_fallback(
                model_error, model_name, generation_config, document_part, prompt, root_key
            )
            if fallback_result is not None:
                return fallback_result
            # Re-raise other errors
            raise
    
    async def _extract_from_text_content(
        self,
        text_content: str,
        json_schema: Optional[Dict[str, Any]] = None,
        instructions: Optional[str] = None,
        root_key: Optional[str] = None,
        filename: str = "document"
        ) -> Dict[str, Any]:
        """
        Extract from text content using Gemini text API.
        
        Args:
            text_content: Extracted text content
            json_schema: JSON schema dictionary (optional)
            instructions: Custom instructions text (optional)
            root_key: Root key name from schema (optional)
            filename: Original filename
            
        Returns:
            Extraction result dictionary (structured if schema provided, description if not)
            
        Raises:
            ValueError: If extracted text is too large
        """
        # Check extracted text size
        if len(text_content) > self.MAX_EXTRACTED_TEXT_LENGTH:
            self.logger.warning(
                f"Extracted text is very large ({len(text_content)} chars), truncating to "
                f"{self.MAX_EXTRACTED_TEXT_LENGTH} characters"
            )
            text_content = text_content[:self.MAX_EXTRACTED_TEXT_LENGTH]
            text_content += "\n\n[Content truncated due to size limits]"
        
        # Build extraction prompt
        prompt = self._build_extraction_prompt(json_schema, instructions, root_key)
        
        # Log content size for debugging (reduced logging for chunk calls)
        is_chunk_call = "_chunk_" in filename
        self.logger.info(f"📝 Text content: {len(text_content)} chars | {filename}")
        
        # Add text content to prompt
        full_prompt = f"""{text_content}

                ---

            {prompt}"""
        
        if not is_chunk_call:
            self.logger.info(f"📊 Full prompt size: {len(full_prompt)} characters")
        
        # Determine model
        default_model = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
        model_name = default_model
        
        # OPTIMIZATION: Scale max_output_tokens based on input size
        # Small chunks (chunk calls) don't need 65K output tokens
        user_override = os.getenv("GEMINI_MAX_OUTPUT_TOKENS")
        if user_override:
            max_output_tokens = int(user_override)
        elif is_chunk_call and len(text_content) < 10000:
            # Small chunk: estimate ~500 output tokens per input row, cap at 8192
            max_output_tokens = min(8192, self.MODEL_MAX_OUTPUT_TOKENS.get(model_name, 8192))
        elif is_chunk_call and len(text_content) < 30000:
            max_output_tokens = min(16384, self.MODEL_MAX_OUTPUT_TOKENS.get(model_name, 16384))
        else:
            max_output_tokens = self._calculate_max_output_tokens(model_name, prompt, safety_margin=500)
        
        generation_config = {
            "max_output_tokens": max_output_tokens,
            "temperature": 0.0,
        }
        
        try:
            try:
                # Configure safety settings to be less restrictive for business data
                safety_settings = {
                    "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
                    "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
                    "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
                    "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE",
                }
                
                model = self.gemini_client.GenerativeModel(
                    model_name, 
                    generation_config=generation_config,
                    safety_settings=safety_settings
                )
                # Run blocking Gemini call in dedicated thread pool for true async with timeout
                # Using self.executor (with 50 workers) instead of None (default 5-10 workers)
                loop = asyncio.get_event_loop()
                gemini_timeout = int(os.getenv("GEMINI_API_TIMEOUT", "300"))  # 5 minutes default
                try:
                    response = await asyncio.wait_for(
                        loop.run_in_executor(self.executor, model.generate_content, full_prompt),
                        timeout=gemini_timeout
                    )
                except asyncio.TimeoutError:
                    raise RuntimeError(
                        f"Gemini API call timed out after {gemini_timeout} seconds ({gemini_timeout//60} minutes). "
                        f"This may indicate network issues, rate limiting, or API overload. "
                        f"Increase timeout with GEMINI_API_TIMEOUT environment variable or check your network/API key."
                    )
                
                # Check for safety blocking
                if not response.parts:
                    finish_reason = response.candidates[0].finish_reason if response.candidates else None
                    self.logger.error(f"❌ Response blocked by safety filters (finish_reason={finish_reason})")
                    if finish_reason == 2:  # SAFETY
                        raise ValueError("Content was blocked by Gemini safety filters. This may be due to the prompt or data content.")
                    raise ValueError(f"No content in response (finish_reason={finish_reason})")
                
                # Parse JSON response
                response_text = response.text
                self.logger.info(f"📥 LLM response size: {len(response_text)} characters")
                
                # Log first and last parts of response for debugging
                if len(response_text) > 500:
                    self.logger.info(f"Response preview (first 1000 chars): {response_text[:1000]}")
                    self.logger.info(f"Response preview (last 1000 chars): {response_text[-1000:]}")
                
                # Check if response seems truncated (ends abruptly)
                # Handle both arrays and objects, accounting for markdown code fences
                response_trimmed = response_text.strip()
                # Strip markdown code fences if present
                if response_trimmed.endswith('```'):
                    response_trimmed = response_trimmed[:-3].strip()
                if response_trimmed.startswith('```json') or response_trimmed.startswith('```'):
                    response_trimmed = response_trimmed.split('\n', 1)[1] if '\n' in response_trimmed else response_trimmed
                
                is_truncated = (
                    response_trimmed.endswith(',') or 
                    (response_text.count('{') > response_text.count('}')) or
                    (response_text.count('[') > response_text.count(']')) or
                    (not response_trimmed.endswith('}') and not response_trimmed.endswith(']'))
                )
                if is_truncated:
                    self.logger.warning("⚠️ Response appears to be truncated - JSON may be incomplete")
                    self.logger.warning(f"⚠️ Unclosed braces: {response_text.count('{') - response_text.count('}')}")
                    self.logger.warning(f"⚠️ Unclosed brackets: {response_text.count('[') - response_text.count(']')}")
                
                try:
                    extraction_result = self._parse_json_response(response_text, root_key)

                    # Normalize simple {"data": [...]} results into the standard
                    # metadata wrapper used by chunked/Excel extractions so that
                    # all rate-sheet responses share a consistent shape.
                    if (
                        isinstance(extraction_result, dict)
                        and "data" in extraction_result
                        and isinstance(extraction_result.get("data"), list)
                        and "document_type" not in extraction_result
                    ):
                        records = extraction_result.get("data", [])
                        # Preserve any non-standard top-level fields while adding metadata
                        other_fields = {
                            k: v
                            for k, v in extraction_result.items()
                            if k != "data"
                        }
                        extraction_result = {
                            "document_type": "fcl_rate_sheet",
                            "confidence": 0.95,
                            "extraction_metadata": {
                                "processing_method": "text_extraction",
                                "total_records": len(records),
                            },
                            "data": records,
                            **other_fields,
                        }
                    
                    # Extract usage_metadata from response and add to extraction_result
                    if hasattr(response, 'usage_metadata'):
                        usage_metadata = response.usage_metadata
                        # Store in extraction_metadata if it exists, otherwise at top level
                        if isinstance(extraction_result, dict):
                            if "extraction_metadata" not in extraction_result:
                                extraction_result["extraction_metadata"] = {}
                            extraction_result["extraction_metadata"]["usage_metadata"] = usage_metadata
                            # Also store at top level for easy access
                            extraction_result["usage_metadata"] = usage_metadata
                            self.logger.debug(f"📊 Extracted usage_metadata from Gemini response")
                    
                    # Log what was extracted and return
                    if isinstance(extraction_result, dict):
                        extracted_keys = list(extraction_result.keys())
                        self.logger.info(f"✅ Extracted keys: {extracted_keys}")
                        return extraction_result
                    elif isinstance(extraction_result, list):
                        self.logger.info(f"✅ Extracted array with {len(extraction_result)} items")
                        # For list results, no missing key check needed (lists don't have keys at root level)
                        
                        # Final validation before returning
                        if extraction_result is None:
                            self.logger.error("❌ Extraction result is None after parsing")
                            raise RuntimeError("Extraction returned None after parsing - this should not happen")
                        return extraction_result
                    else:
                        # Final validation before returning
                        if extraction_result is None:
                            self.logger.error("❌ Extraction result is None after parsing")
                            raise RuntimeError("Extraction returned None after parsing - this should not happen")
                        return extraction_result
                        
                except (ValueError, json.JSONDecodeError) as parse_error:
                    # If parsing fails and response is truncated, retry once with higher output limits
                    # (and a strong fallback model) before resorting to partial extraction.
                    if is_truncated:
                        self.logger.warning("⚠️ Response appears truncated; retrying once with higher output limits...")
                        try:
                            gemini_timeout = int(os.getenv("GEMINI_API_TIMEOUT", "300"))
                            safety_settings = {
                                "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
                                "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
                                "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
                                "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE",
                            }

                            retry_model_name = (
                                model_name if model_name == "gemini-2.5-pro" else "gemini-2.5-pro"
                            )
                            retry_max_tokens = self.MODEL_MAX_OUTPUT_TOKENS.get(
                                retry_model_name,
                                max_output_tokens
                            )
                            retry_generation_config = {
                                "max_output_tokens": retry_max_tokens,
                                "temperature": 0.0,
                            }

                            retry_model = self.gemini_client.GenerativeModel(
                                retry_model_name,
                                generation_config=retry_generation_config,
                                safety_settings=safety_settings,
                            )
                            loop = asyncio.get_event_loop()
                            retry_response = await asyncio.wait_for(
                                loop.run_in_executor(self.executor, retry_model.generate_content, full_prompt),
                                timeout=gemini_timeout,
                            )
                            retry_text = retry_response.text if hasattr(retry_response, "text") else ""
                            self.logger.info(
                                f"📥 Retry LLM response size: {len(retry_text)} characters (model={retry_model_name})"
                            )
                            extraction_result = self._parse_json_response(retry_text, root_key)

                            # Ensure retry usage metadata is preserved when available
                            if hasattr(retry_response, "usage_metadata") and isinstance(extraction_result, dict):
                                if "extraction_metadata" not in extraction_result:
                                    extraction_result["extraction_metadata"] = {}
                                extraction_result["extraction_metadata"]["usage_metadata"] = retry_response.usage_metadata
                                extraction_result["usage_metadata"] = retry_response.usage_metadata

                            self.logger.warning("✅ Retry succeeded; returning non-truncated JSON")
                            return extraction_result
                        except Exception as retry_error:
                            self.logger.error(f"❌ Retry after truncation failed: {retry_error}")

                        # If retry fails, attempt to extract partial data
                        self.logger.warning("⚠️ Attempting to extract partial data from truncated response...")
                        try:
                            extraction_result = self._extract_partial_data_from_truncated_response(
                                response_text, json_schema, root_key
                            )
                            if extraction_result:
                                self.logger.warning("⚠️ Successfully extracted partial data from truncated response")
                                if "validation_warnings" not in extraction_result or extraction_result.get("validation_warnings") is None:
                                    extraction_result["validation_warnings"] = []
                                extraction_result["validation_warnings"].append({
                                    "code": "response_truncated",
                                    "message": f"Response was truncated. Partial data extracted. Consider using a model with higher output limits (e.g., gemini-2.0-flash or gemini-2.5-pro). Current model: {model_name}"
                                })
                                return extraction_result
                        except Exception as partial_error:
                            self.logger.error(f"❌ Failed to extract partial data: {partial_error}")
                    
                    # Re-raise the original parsing error
                    raise
                    
            except Exception as model_error:
                # Try model error handling with fallback (DRY - async version)
                fallback_result = await self._handle_model_error_with_fallback_async(
                    model_error, model_name, generation_config, full_prompt, root_key
                )
                if fallback_result is not None:
                    return fallback_result
                # Re-raise other errors to be handled by existing error handling
                raise
                
        except (ValueError, json.JSONDecodeError) as e:
            error_str = str(e).lower()
            is_truncation_error = (
                "truncated" in error_str or
                "truncation" in error_str or
                "incomplete" in error_str or
                "cut off" in error_str
            )
            
            if is_truncation_error:
                model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
                self.logger.error(f"❌ Response truncation detected: {e}")
                self.logger.error(f"❌ Current model: {model_name}")
                self.logger.error(f"❌ SUGGESTION: Use a model with higher output limits")
                self.logger.error(f"❌ Try: DOCUMENT_EXTRACTION_MODEL=gemini-2.5-pro or DOCUMENT_EXTRACTION_MODEL=gemini-2.0-flash")
                self.logger.error(f"❌ Note: Check available models using ListModels API or see: https://ai.google.dev/gemini-api/docs/models")
                raise RuntimeError(
                    f"Response was truncated due to output token limits. "
                    f"Current model: {model_name}. "
                    f"Please use a model with higher output limits (e.g., gemini-2.0-flash or gemini-2.5-pro) "
                    f"by setting DOCUMENT_EXTRACTION_MODEL environment variable. "
                    f"Check available models at: https://ai.google.dev/gemini-api/docs/models"
                ) from e
            else:
                self.logger.error(f"❌ JSON parsing failed: {e}")
                raise
                
        except Exception as e:
            error_str = str(e)
            
            if "API key not valid" in error_str or "API_KEY_INVALID" in error_str or "INVALID_ARGUMENT" in error_str:
                self.logger.error(f"❌ Invalid API key: {e}")
                raise ValueError(
                    "Invalid Google Gemini API key. Please check your GOOGLE_API_KEY in .env file."
                ) from e
            
            # No retries - fail immediately
            self.logger.error(f"❌ Extraction failed: {e}")
            raise RuntimeError(f"Document extraction failed: {error_str}") from e
    
    async def _extract_from_docx(
        self,
        file_info: Dict[str, Any],
        json_schema: Optional[Dict[str, Any]] = None,
        instructions: Optional[str] = None,
        root_key: Optional[str] = None
        ) -> Dict[str, Any]:
        """
        Extract from DOCX - extract text and use text-based Gemini API.
        
        Raises:
            RuntimeError: If python-docx is not installed
            ValueError: If file is corrupted or cannot be read
        """
        filename = file_info.get("filename", "document.docx")
        file_bytes = file_info.get("file_bytes")
        
        if not file_bytes:
            raise ValueError("No file_bytes available for DOCX processing")
        
        if not HAS_DOCX:
            raise RuntimeError(
                "python-docx library not available. Install with: pip install python-docx"
            )
        
        self.logger.info(f"📄 Processing DOCX: {filename}")
        
        try:
            # Extract text from DOCX
            doc = DocxDocument(io.BytesIO(file_bytes))
        except Exception as e:
            error_msg = str(e).lower()
            if "encrypted" in error_msg or "password" in error_msg:
                raise ValueError(
                    "DOCX file appears to be password-protected or encrypted. "
                    "Please provide an unencrypted document."
                ) from e
            elif "corrupt" in error_msg or "invalid" in error_msg or "not a valid" in error_msg:
                raise ValueError(
                    f"DOCX file appears to be corrupted or invalid: {e}"
                ) from e
            else:
                raise ValueError(
                    f"Failed to read DOCX file. The file may be corrupted or in an unsupported format: {e}"
                ) from e
        
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        
        # Extract tables
        tables = []
        try:
            for table in doc.tables:
                table_data = []
                for row in table.rows:
                    row_data = [cell.text for cell in row.cells]
                    table_data.append(row_data)
                tables.append(table_data)
        except Exception as e:
            self.logger.warning(f"Failed to extract some tables from DOCX: {e}")
        
        # Combine text content
        full_text = "\n\n".join(paragraphs)
        if tables:
            full_text += "\n\n=== TABLES ===\n\n"
            for i, table in enumerate(tables):
                full_text += f"Table {i+1}:\n"
                for row in table:
                    full_text += " | ".join(str(cell) for cell in row) + "\n"
                full_text += "\n"
        
        if not full_text.strip():
            raise ValueError(
                "DOCX file appears to be empty or contains no extractable text content"
            )
        
        # Use text-based extraction
        return await self._extract_from_text_content(full_text, json_schema, instructions, root_key, filename)
    
    async def _extract_from_eml(
        self,
        file_info: Dict[str, Any],
        json_schema: Optional[Dict[str, Any]] = None,
        instructions: Optional[str] = None,
        root_key: Optional[str] = None
        ) -> Dict[str, Any]:
        """
        Extract from EML (email) files - parse email structure and extract text/tables.
        
        This method:
        1. Parses email headers and body
        2. Extracts HTML tables and converts to structured text
        3. Handles multi-destination rows and container types
        4. Parses surcharges and rate information
        
        Raises:
            ValueError: If file is corrupted or cannot be parsed
        """
        filename = file_info.get("filename", "document.eml")
        file_bytes = file_info.get("file_bytes")
        
        if not file_bytes:
            raise ValueError("No file_bytes available for EML processing")
        
        self.logger.info(f"📧 Processing EML: {filename}")
        
        try:
            # Import EML parser utility
            import sys
            from pathlib import Path
            
            # Add parent directory to sys.path to import eml_parser_utils
            parent_dir = Path(__file__).parent.parent
            if str(parent_dir) not in sys.path:
                sys.path.insert(0, str(parent_dir))
            
            from eml_parser_utils import extract_text_from_eml
            
            # Extract text content from EML
            full_text = extract_text_from_eml(file_bytes)
            
        except ImportError as e:
            raise RuntimeError(
                f"Failed to import eml_parser_utils: {e}. "
                "Make sure eml_parser_utils.py is in the freight_fast_api_services directory."
            ) from e
        except Exception as e:
            error_msg = str(e).lower()
            if "corrupt" in error_msg or "invalid" in error_msg or "not a valid" in error_msg:
                raise ValueError(
                    f"EML file appears to be corrupted or invalid: {e}"
                ) from e
            else:
                raise ValueError(
                    f"Failed to parse EML file. The file may be corrupted or in an unsupported format: {e}"
                ) from e
        
        if not full_text.strip():
            raise ValueError(
                "EML file appears to be empty or contains no extractable text content"
            )
        
        self.logger.info(f"📧 Extracted {len(full_text)} characters from EML file")
        
        # Use text-based extraction
        return await self._extract_from_text_content(full_text, json_schema, instructions, root_key, filename)
    
    async def _extract_from_xlsx_chunked(
        self,
        file_info: Dict[str, Any],
        json_schema: Optional[Dict[str, Any]] = None,
        instructions: Optional[str] = None,
        root_key: Optional[str] = None,
        chunk_size: int = 8,
        orchestration_config: Optional[Dict[str, Any]] = None
        ) -> Dict[str, Any]:
        """
        Extract from XLSX using chunked processing to avoid token limits.

        Args:
            file_info: File information
            json_schema: JSON schema (must be array type)
            instructions: Custom instructions
            root_key: Root key name
            chunk_size: Number of rows to process per chunk (default: 25)

        Returns:
            Combined extraction result
        """
        import asyncio
        import time
        
        filename = file_info.get("filename", "document.xlsx")
        file_bytes = file_info.get("file_bytes")

        if not HAS_PANDAS:
            raise RuntimeError("pandas library not available. Install with: pip install pandas openpyxl")

        self.logger.info(f"📊 Processing XLSX (chunked): {filename} (chunk_size: {chunk_size})")

        # Read the Excel file
        excel_file = pd.ExcelFile(io.BytesIO(file_bytes))

        # Prefer sheet name from instructions (e.g. "RATE SHEET")
        preferred_sheet = self._get_sheet_name_from_instructions(instructions)
        if preferred_sheet:
            sheet_names_lower = {s.lower(): s for s in excel_file.sheet_names}
            if preferred_sheet in excel_file.sheet_names:
                main_sheet = preferred_sheet
                self.logger.info(f"📋 Using sheet from instructions: '{main_sheet}'")
            elif preferred_sheet.lower() in sheet_names_lower:
                main_sheet = sheet_names_lower[preferred_sheet.lower()]
                self.logger.info(f"📋 Using sheet from instructions (case-insensitive): '{main_sheet}'")
            else:
                main_sheet = None
        else:
            main_sheet = None
        if not main_sheet:
            max_rows = 0
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(excel_file, sheet_name=sheet_name, nrows=5)
                if len(df) > max_rows and len(df.columns) > 5:
                    max_rows = len(df)
                    main_sheet = sheet_name
            if not main_sheet:
                main_sheet = excel_file.sheet_names[0]

        # Read full data sheet with merged cells expanded (avoids losing destinations)
        df_full = self._read_excel_sheet_with_merged_cells(file_bytes, main_sheet)
        if df_full is None or (isinstance(df_full, pd.DataFrame) and df_full.empty):
            df_full = pd.read_excel(excel_file, sheet_name=main_sheet)
        total_rows = len(df_full)

        self.logger.info(f"📊 Total rows in sheet: {total_rows}")

        # Process in chunks
        all_chunks_results = []

        # Track usage metadata for metering
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0

        for start_idx in range(0, total_rows, chunk_size):
            end_idx = min(start_idx + chunk_size, total_rows)
            chunk_df = df_full.iloc[start_idx:end_idx].copy()

            self.logger.info(f"🔄 Processing chunk {start_idx//chunk_size + 1}: rows {start_idx}-{end_idx-1}")

            # Convert chunk to JSON: preserve all values (avoids data loss in serialization)
            chunk_json = chunk_df.to_json(
                orient='records',
                indent=2,
                date_format='iso',
                default_handler=str,
            )
            self.logger.info(f"📄 Excel to JSON conversion for chunk {start_idx//chunk_size + 1}:\n{chunk_json}")
            
            chunk_text = f"Excel File: {filename}\n\n"
            chunk_text += f"Sheet: {main_sheet} (rows {start_idx}-{end_idx-1})\n\n"
            chunk_text += f"{'='*80}\n"
            chunk_text += f"INPUT DATA (JSON format)\n"
            chunk_text += f"Chunk: {start_idx//chunk_size + 1}/{((total_rows - 1) // chunk_size) + 1}\n"
            chunk_text += f"Rows: {len(chunk_df)}\n"
            chunk_text += f"{'='*80}\n\n"
            chunk_text += chunk_json + "\n\n"

            # Create streamlined chunk-specific instructions with expected record count
            num_rows = end_idx - start_idx
            expected_min = max(1, num_rows)
            chunk_instructions = f"""Transform INPUT JSON to OUTPUT JSON matching the schema. Chunk {start_idx//chunk_size + 1}/{((total_rows - 1) // chunk_size) + 1}.

                **INPUT:** {num_rows} rows in JSON array format (rows {start_idx}-{end_idx-1})

                **OUTPUT:** Return format per schema (e.g. {{"data": [...]}} or direct array).

                **CRITICAL - COMPLETENESS:**
                - Process EVERY row in this chunk. Do NOT skip rows. Minimum expected: ~{expected_min} to {num_rows * 2} records (1-2 per row).
                1. Process EVERY row ({num_rows} rows total)
                2. Each row → 1 or 2 output objects (20ft and 40ft container types as per schema)
                3. Include ALL job_cost_items and surcharges from the Excel data
                4. Missing data → null
                5. ONLY return JSON - no markdown
                6. Return format MUST match the JSON schema structure exactly

                {instructions if instructions else ''}"""

            # Extract this chunk
            self.logger.info(f"⏳ Starting extraction for chunk {start_idx//chunk_size + 1}...")
            chunk_result = await self._extract_from_text_content(
                chunk_text, json_schema, chunk_instructions, root_key, f"{filename}_chunk_{start_idx//chunk_size + 1}"
            )
            self.logger.info(f"✅ Completed extraction for chunk {start_idx//chunk_size + 1}")

            # Extract usage_metadata from chunk result
            chunk_usage_metadata = None
            if isinstance(chunk_result, dict):
                chunk_usage_metadata = chunk_result.get("usage_metadata")
                if not chunk_usage_metadata and "extraction_metadata" in chunk_result:
                    chunk_usage_metadata = chunk_result.get("extraction_metadata", {}).get("usage_metadata")

                # Aggregate usage metadata
                if chunk_usage_metadata:
                    if hasattr(chunk_usage_metadata, 'prompt_token_count'):
                        total_prompt_tokens += getattr(chunk_usage_metadata, 'prompt_token_count', 0) or 0
                    elif hasattr(chunk_usage_metadata, 'prompt_tokens'):
                        total_prompt_tokens += getattr(chunk_usage_metadata, 'prompt_tokens', 0) or 0

                    if hasattr(chunk_usage_metadata, 'candidates_token_count'):
                        total_completion_tokens += getattr(chunk_usage_metadata, 'candidates_token_count', 0) or 0
                    elif hasattr(chunk_usage_metadata, 'completion_tokens'):
                        total_completion_tokens += getattr(chunk_usage_metadata, 'completion_tokens', 0) or 0

                    if hasattr(chunk_usage_metadata, 'total_token_count'):
                        total_tokens += getattr(chunk_usage_metadata, 'total_token_count', 0) or 0
                    elif hasattr(chunk_usage_metadata, 'total_tokens'):
                        total_tokens += getattr(chunk_usage_metadata, 'total_tokens', 0) or 0

            # Extract the array from the result - try multiple property names
            extracted_count = 0
            if isinstance(chunk_result, dict):
                # Try common array property names in order of likelihood
                for prop_name in [root_key, "rows", "data", "items"]:
                    if prop_name and prop_name in chunk_result and isinstance(chunk_result[prop_name], list):
                        all_chunks_results.extend(chunk_result[prop_name])
                        extracted_count = len(chunk_result[prop_name])
                        break
                
                if extracted_count > 0:
                    self.logger.info(f"✅ Chunk {start_idx//chunk_size + 1}: extracted {extracted_count} objects")
                else:
                    # Check if it's a single object result (fallback)
                    if all(key in chunk_result for key in ['rate_sheet_id', 'destination_port_id', 'job_cost_items']):
                        all_chunks_results.append(chunk_result)
                        self.logger.info(f"✅ Chunk {start_idx//chunk_size + 1}: extracted 1 object (single result)")
                    else:
                        self.logger.warning(f"⚠️ Unexpected chunk result format: {type(chunk_result)}")
                        self.logger.warning(f"⚠️ Chunk result keys: {list(chunk_result.keys())}")
            elif isinstance(chunk_result, list):
                all_chunks_results.extend(chunk_result)
                self.logger.info(f"✅ Chunk {start_idx//chunk_size + 1}: extracted {len(chunk_result)} objects")
            else:
                self.logger.warning(f"⚠️ Unexpected chunk result type: {type(chunk_result)}")

            # Trigger Step Functions for this chunk if orchestration is enabled
            if orchestration_config and orchestration_config.get("orchestration") == "aws":
                try:
                    # Get model name for metering
                    model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
                    
                    # Prepare metering for this chunk
                    chunk_metering = {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "model": model_name
                    }
                    
                    if chunk_usage_metadata:
                        if hasattr(chunk_usage_metadata, 'prompt_token_count'):
                            chunk_metering["prompt_tokens"] = getattr(chunk_usage_metadata, 'prompt_token_count', 0)
                        elif hasattr(chunk_usage_metadata, 'prompt_tokens'):
                            chunk_metering["prompt_tokens"] = getattr(chunk_usage_metadata, 'prompt_tokens', 0)
                            
                        if hasattr(chunk_usage_metadata, 'candidates_token_count'):
                            chunk_metering["completion_tokens"] = getattr(chunk_usage_metadata, 'candidates_token_count', 0)
                        elif hasattr(chunk_usage_metadata, 'completion_tokens'):
                            chunk_metering["completion_tokens"] = getattr(chunk_usage_metadata, 'completion_tokens', 0)
                            
                        if hasattr(chunk_usage_metadata, 'total_token_count'):
                            chunk_metering["total_tokens"] = getattr(chunk_usage_metadata, 'total_token_count', 0)
                        elif hasattr(chunk_usage_metadata, 'total_tokens'):
                            chunk_metering["total_tokens"] = getattr(chunk_usage_metadata, 'total_tokens', 0)

                    # Prepare input data for Step Functions
                    total_chunks_count = ((total_rows - 1) // chunk_size) + 1
                    current_chunk_index = start_idx // chunk_size + 1
                    is_last_chunk = (end_idx >= total_rows)
                    chunk_payload = {
                        "user_input": orchestration_config.get("user_input", {}),
                        "extraction_result": chunk_result.get(root_key or "data", []) if isinstance(chunk_result, dict) else chunk_result,
                        "status_code": 200,
                        "message": f"Chunk {current_chunk_index}/{total_chunks_count} extracted successfully",
                        "metering": chunk_metering,
                        "extraction_done": is_last_chunk,
                        "chunk_metadata": {
                            "chunk_index": current_chunk_index,
                            "total_chunks": total_chunks_count,
                            "start_row": start_idx,
                            "end_row": end_idx,
                            "sheet_name": main_sheet,
                            "is_incremental": True
                        }
                    }
                    
                    # Assign extraction_id if available
                    extraction_id = orchestration_config.get("extraction_id")
                    execution_name = None
                    if extraction_id:
                        execution_name = f"{extraction_id}-chunk-{start_idx//chunk_size + 1}"
                    
                    self.logger.info(f"🚀 Triggering Step Functions for chunk {start_idx//chunk_size + 1}")
                    await asyncio.get_event_loop().run_in_executor(
                        None,
                        self.trigger_step_functions_execution,
                        orchestration_config.get("step_function_arn"),
                        chunk_payload,
                        execution_name,
                        orchestration_config.get("aws_region"),
                        orchestration_config.get("aws_access_key_id"),
                        orchestration_config.get("aws_secret_access_key")
                    )
                except Exception as sf_err:
                    self.logger.error(f"⚠️ Failed to trigger Step Functions for chunk {start_idx//chunk_size + 1}: {sf_err}")

        # Combine all results - use the detected array property name
        array_key = root_key if root_key else "data"
        combined_result = {
            "document_type": "fcl_rate_sheet",
            "confidence": 0.95,
            "extraction_metadata": {
                "processing_method": "chunked_excel_extraction",
                "total_rows": total_rows,
                "chunks_processed": len(range(0, total_rows, chunk_size)),
                "chunk_size": chunk_size,
                "total_objects": len(all_chunks_results)
            },
            array_key: all_chunks_results,
            "missing_fields": [],
            "validation_errors": []
        }

        # Add aggregated usage_metadata if we have token data
        if total_tokens > 0 or total_prompt_tokens > 0 or total_completion_tokens > 0:
            aggregated_usage = {
                "prompt_token_count": total_prompt_tokens,
                "candidates_token_count": total_completion_tokens,
                "total_token_count": total_tokens
            }
            combined_result["extraction_metadata"]["usage_metadata"] = aggregated_usage
            combined_result["usage_metadata"] = aggregated_usage
            self.logger.info(
                f"📊 Aggregated usage across {len(range(0, total_rows, chunk_size))} chunks: "
                f"prompt={total_prompt_tokens}, completion={total_completion_tokens}, total={total_tokens}"
            )

        self.logger.info(f"🎯 Combined result: {len(all_chunks_results)} total objects from {total_rows} rows")
        self.logger.info(f"✅ Returning sequential extraction result with {len(all_chunks_results)} records")
        return combined_result

    def _detect_array_schema_structure(self, json_schema: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
        """
        Detect if schema expects array/list of objects (for chunked processing).
        
        Args:
            json_schema: JSON schema dictionary
            
        Returns:
            Tuple of (is_array_schema, array_property_name)
            - is_array_schema: True if schema expects multiple rows/items
            - array_property_name: Name of the array property (e.g., "rows", "data", "items")
        """
        if not json_schema:
            return False, None
        
        # Case 1: Root is array type
        if json_schema.get("type") == "array":
            return True, "data"  # Use default wrapper key
        
        # Case 2: Root is object with array property (most common)
        if json_schema.get("type") == "object":
            properties = json_schema.get("properties", {})
            
            # Look for common array property names
            array_property_names = ["rows", "data", "items", "records", "results"]
            
            for prop_name in array_property_names:
                if prop_name in properties:
                    prop_schema = properties[prop_name]
                    if isinstance(prop_schema, dict) and prop_schema.get("type") == "array":
                        # Found array property
                        items_schema = prop_schema.get("items", {})
                        if isinstance(items_schema, dict) and items_schema.get("type") == "object":
                            # Array of objects - perfect for chunking
                            return True, prop_name
            
            # Check if any property is an array of objects (fallback)
            for prop_name, prop_schema in properties.items():
                if isinstance(prop_schema, dict) and prop_schema.get("type") == "array":
                    items_schema = prop_schema.get("items", {})
                    if isinstance(items_schema, dict) and items_schema.get("type") == "object":
                        return True, prop_name
        
        return False, None
    
    def _find_main_sheet(self, excel_file) -> str:
        """
        Find the main data sheet in an Excel file.
        
        Args:
            excel_file: pandas ExcelFile object
            
        Returns:
            Name of the main data sheet
        """
        main_sheet = None
        max_score = 0
        
        for sheet_name in excel_file.sheet_names:
            try:
                df = pd.read_excel(excel_file, sheet_name=sheet_name, nrows=5)
                score = len(df.columns)
                if score > max_score and len(df.columns) > 3:
                    max_score = score
                    main_sheet = sheet_name
            except:
                continue
        
        return main_sheet or excel_file.sheet_names[0]

    def _get_sheet_name_from_instructions(self, instructions: Optional[str]) -> Optional[str]:
        """
        Parse instructions for preferred sheet name (e.g. 'SHEET TO PROCESS: `RATE SHEET`').
        Returns the sheet name if found, else None.
        """
        names = self._get_sheet_names_from_instructions(instructions)
        return names[0] if names else None

    def _get_sheet_names_from_instructions(self, instructions: Optional[str]) -> Optional[List[str]]:
        """
        Parse instructions for one or more sheet names.
        - "SHEETS TO PROCESS: `Sheet1`, `Sheet2`, `Sheet3`" → list of sheet names
        - "SHEET TO PROCESS: `RATE SHEET`" → list of one name
        Returns list of sheet names if found, else None.
        """
        if not instructions or not isinstance(instructions, str):
            return None
        # Plural: SHEETS TO PROCESS: `A`, `B`, `C` (comma-separated, backtick-quoted)
        multi_match = re.search(
            r"SHEETS TO PROCESS:\s*([^\n]+)",
            instructions,
            re.IGNORECASE,
        )
        if multi_match:
            raw = multi_match.group(1).strip()
            # Split by comma and strip backticks/quotes from each name
            names = []
            for part in re.split(r",", raw):
                name = re.sub(r"^[`\"'\s]+|[`\"'\s]+$", "", part.strip())
                if name and len(name) < 200:
                    names.append(name)
            if names:
                return names
        # Singular: SHEET TO PROCESS: `RATE SHEET` or SHEET TO PROCESS: "RATE SHEET"
        for pattern in [
            r"SHEET TO PROCESS:\s*[`\"']([^`\"']+)[`\"']",
            r"SHEET TO PROCESS:\s*(\S+)",
            r"Sheet to process:\s*[`\"']?([^`\"'\n]+)",
        ]:
            match = re.search(pattern, instructions, re.IGNORECASE)
            if match:
                name = match.group(1).strip()
                if name and len(name) < 200:
                    return [name]
        return None

    def _read_excel_sheet_with_merged_cells(
        self,
        file_bytes: bytes,
        sheet_name: str,
        engine: str = "openpyxl",
        ) -> Optional["pd.DataFrame"]:
        """
        Read an Excel sheet and expand merged cells so every cell has the value
        (pandas normally leaves merged cells as NaN except the top-left).
        This prevents losing destinations when rate sheets use merged cells.
        Falls back to pandas read_excel if openpyxl is not available.
        """
        if not HAS_PANDAS:
            return None
        if not HAS_OPENPYXL or openpyxl is None:
            try:
                return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name, engine=engine)
            except Exception:
                return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)
        try:
            wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=False, data_only=True)
            if sheet_name not in wb.sheetnames:
                sheet_name = wb.sheetnames[0]
            ws = wb[sheet_name]
            # Build a grid: for each cell, get value (after expanding merged ranges)
            merged_map = {}
            for merged_range in list(ws.merged_cells.ranges):
                min_col, min_row = merged_range.min_col, merged_range.min_row
                max_col, max_row = merged_range.max_col, merged_range.max_row
                top_left_cell = ws.cell(row=min_row, column=min_col)
                val = top_left_cell.value
                for row in range(min_row, max_row + 1):
                    for col in range(min_col, max_col + 1):
                        merged_map[(row, col)] = val
            # Read all used rows/cols into a list of lists
            max_row = ws.max_row
            max_col = ws.max_column
            if max_row < 1 or max_col < 1:
                wb.close()
                return pd.DataFrame()
            rows = []
            for r in range(1, max_row + 1):
                row_data = []
                for c in range(1, max_col + 1):
                    cell = ws.cell(row=r, column=c)
                    v = merged_map.get((r, c), cell.value)
                    if v is not None and not (isinstance(v, float) and str(v) == "nan"):
                        row_data.append(v)
                    else:
                        row_data.append(cell.value)
                # Pad row to max_col so all rows have same length
                while len(row_data) < max_col:
                    row_data.append(None)
                rows.append(row_data[:max_col])
            wb.close()
            if not rows:
                return pd.DataFrame()
            # First row as header; ensure column names are unique strings
            header = rows[0]
            col_names = []
            seen = {}
            for i, c in enumerate(header):
                name = str(c).strip() if c is not None and not (isinstance(c, float) and str(c) == "nan") else ""
                if not name:
                    name = f"Unnamed_{i}"
                if name in seen:
                    seen[name] += 1
                    name = f"{name}_{seen[name]}"
                else:
                    seen[name] = 0
                col_names.append(name)
            df = pd.DataFrame(rows[1:], columns=col_names)
            return df
        except Exception as e:
            self.logger.warning(f"openpyxl merged-cell read failed: {e}, falling back to pandas read_excel")
            try:
                return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name, engine="openpyxl")
            except Exception:
                return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)

    async def _extract_from_xlsx_chunked_parallel(
        self,
        file_info: Dict[str, Any],
        json_schema: Optional[Dict[str, Any]] = None,
        instructions: Optional[str] = None,
        root_key: Optional[str] = None,
        chunk_size: int = 8,
        max_concurrent: int = 15,
        orchestration_config: Optional[Dict[str, Any]] = None
        ) -> Dict[str, Any]:
        """
        Extract from XLSX using parallel chunk processing.
        
        Args:
            file_info: File information dictionary
            json_schema: JSON schema (must be array type)
            instructions: Extraction instructions
            root_key: Root key for data
            chunk_size: Number of rows per chunk
            max_concurrent: Maximum concurrent chunks to process
            
        Returns:
            Combined extraction result
        """
        import asyncio
        import time
        
        filename = file_info.get("filename", "document.xlsx")
        file_bytes = file_info.get("file_bytes")
        
        if not HAS_PANDAS:
            raise RuntimeError("pandas library not available. Install with: pip install pandas openpyxl")
        
        self.logger.info(
            f"📊 Processing XLSX (parallel): {filename} "
            f"(chunk_size: {chunk_size}, max_concurrent: {max_concurrent})"
        )
        
        excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
        # Resolve sheet name(s) from instructions (single or SHEETS TO PROCESS: `A`, `B`, `C`)
        preferred_sheets = self._get_sheet_names_from_instructions(instructions)
        # Normalize by stripping so "AUS NZ" matches workbook "AUS NZ " (trailing space)
        sheet_names_stripped = {s.strip(): s for s in excel_file.sheet_names}
        sheet_names_lower = {s.strip().lower(): s for s in excel_file.sheet_names}
        if preferred_sheets:
            resolved_sheets = []
            for s in preferred_sheets:
                name = s.strip()
                if name in excel_file.sheet_names:
                    resolved_sheets.append(name)
                elif name in sheet_names_stripped:
                    resolved_sheets.append(sheet_names_stripped[name])
                elif name.lower() in sheet_names_lower:
                    resolved_sheets.append(sheet_names_lower[name.lower()])
                else:
                    self.logger.warning(f"📋 Sheet '{s}' not found in workbook, skipping")
            sheet_names = resolved_sheets if resolved_sheets else [self._find_main_sheet(excel_file)]
            if len(preferred_sheets) > 1:
                self.logger.info(f"📋 Using {len(sheet_names)} sheets from instructions: {sheet_names}")
            else:
                self.logger.info(f"📋 Using sheet from instructions: '{sheet_names[0]}'")
        else:
            sheet_names = [self._find_main_sheet(excel_file)]
        
        all_results: List[Dict[str, Any]] = []
        total_rows_all = 0
        total_chunks_all = 0
        failed_chunks_all = 0
        start_time = time.time()

        # Track usage metadata for metering
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        
        for main_sheet in sheet_names:
            # Read with merged cells expanded so no destinations are lost
            df_full = self._read_excel_sheet_with_merged_cells(file_bytes, main_sheet)
            if df_full is None or (isinstance(df_full, pd.DataFrame) and df_full.empty):
                df_full = pd.read_excel(excel_file, sheet_name=main_sheet)
            
            # OPTIMIZATION: Remove empty and meaningless rows to avoid processing them
            original_rows = len(df_full)
            
            # Step 1: Remove completely empty rows (all null)
            df_full = df_full.dropna(how='all')
            
            # Step 2: Remove rows with < 20% non-null values (likely headers, footers, or junk)
            # Calculate non-null percentage for each row
            non_null_pct = df_full.notna().sum(axis=1) / len(df_full.columns)
            df_full = df_full[non_null_pct >= 0.2]  # Keep rows with at least 20% data
            
            # Step 3: Reset index
            df_full = df_full.reset_index(drop=True)
            rows_removed = original_rows - len(df_full)
            
            total_rows = len(df_full)
            total_rows_all += total_rows
            
            if rows_removed > 0:
                self.logger.info(
                    f"🧹 Removed {rows_removed} sparse/empty rows from sheet '{main_sheet}' "
                    f"({original_rows} → {total_rows} rows, threshold: 20% non-null)"
                )
            
            self.logger.info(
                f"📋 Sheet: '{main_sheet}', Rows: {total_rows} (merged cells expanded), "
                f"Expected chunks: {(total_rows + chunk_size - 1) // chunk_size}"
            )
            
            chunks = []
            for start_row in range(0, total_rows, chunk_size):
                end_row = min(start_row + chunk_size, total_rows)
                chunk_df = df_full.iloc[start_row:end_row].copy()
                chunks.append({
                    "df": chunk_df,
                    "start_row": start_row,
                    "end_row": end_row,
                    "index": len(chunks),
                    "sheet_name": main_sheet,
                    "total_chunks_sheet": (total_rows + chunk_size - 1) // chunk_size,
                })
            total_chunks_all += len(chunks)
            
            semaphore = asyncio.Semaphore(max_concurrent)
            
            async def process_chunk_with_limit(chunk_info: Dict[str, Any]) -> List[Dict[str, Any]]:
                async with semaphore:
                    chunk_idx = chunk_info["index"]
                    chunk_df = chunk_info["df"]
                    start_row = chunk_info["start_row"]
                    end_row = chunk_info["end_row"]
                    sheet_name = chunk_info.get("sheet_name", "")
                    total_chunks_sheet = chunk_info.get("total_chunks_sheet", 1)
                    
                    # OPTIMIZATION 1: Skip chunks with no meaningful data (avoid wasting API calls)
                    non_null_count = chunk_df.notna().sum().sum()
                    total_cells = chunk_df.shape[0] * chunk_df.shape[1]
                    non_null_pct = non_null_count / total_cells if total_cells > 0 else 0
                    if non_null_pct < 0.1:  # Less than 10% of cells have data
                        self.logger.info(
                            f"⏭️ Skipping chunk {chunk_idx + 1}/{total_chunks_sheet}: "
                            f"only {non_null_pct:.0%} non-null cells ({non_null_count}/{total_cells})"
                        )
                        return {"data": [], "usage_metadata": None}
                    
                    self.logger.info(
                        f"🔄 Processing chunk {chunk_idx + 1}/{total_chunks_sheet}: "
                        f"rows {start_row}-{end_row-1} ({non_null_pct:.0%} data density)"
                    )
                    
                    try:
                        chunk_json = chunk_df.to_json(
                            orient='records',
                            indent=2,
                            date_format='iso',
                            default_handler=str,
                        )
                        self.logger.info(f"📄 Excel to JSON for chunk {chunk_idx + 1}/{total_chunks_sheet} ({len(chunk_json)} chars)")
                        
                        chunk_text = f"""Excel File: {filename}
                            Sheet: {sheet_name} | Chunk: {chunk_idx + 1}/{total_chunks_sheet} | Rows: {start_row}-{end_row-1} ({len(chunk_df)} rows)

                            {chunk_json}"""
                                                    
                        expected_min_records = max(1, len(chunk_df))
                        chunk_instructions = f"""Transform INPUT JSON to OUTPUT JSON matching the schema. Chunk {chunk_idx + 1}/{total_chunks_sheet}.
**INPUT:** {len(chunk_df)} rows (rows {start_row}-{end_row-1}). Return {{"data": [...]}} matching schema.
**RULES:** Process ALL rows. Each row → 1-2 records (20ft, 40ft). Missing → null. ONLY valid JSON.
{instructions if instructions else ''}"""
                        
                        chunk_result = await self._extract_from_text_content(
                            chunk_text,
                            json_schema,
                            chunk_instructions,
                            root_key,
                            f"{filename}_chunk_{chunk_idx + 1}"
                        )

                        chunk_data = []
                        chunk_usage_metadata = None
                        if isinstance(chunk_result, dict):
                            # Extract usage_metadata from chunk result
                            chunk_usage_metadata = chunk_result.get("usage_metadata")
                            if not chunk_usage_metadata and "extraction_metadata" in chunk_result:
                                chunk_usage_metadata = chunk_result.get("extraction_metadata", {}).get("usage_metadata")

                            for prop_name in [root_key, "rows", "data", "items"]:
                                if prop_name and prop_name in chunk_result and isinstance(chunk_result[prop_name], list):
                                    chunk_data = chunk_result[prop_name]
                                    break
                            if not chunk_data:
                                self.logger.warning(f"⚠️ No array data found in chunk {chunk_idx + 1} result")
                        elif isinstance(chunk_result, list):
                            chunk_data = chunk_result
                        else:
                            self.logger.warning(f"⚠️ Unexpected result format for chunk {chunk_idx + 1}")
                        
                        if len(chunk_data) < expected_min_records and len(chunk_df) >= 3:
                            self.logger.warning(
                                f"⚠️ Chunk {chunk_idx + 1} returned {len(chunk_data)} records (expected ≥{expected_min_records}). Retrying once."
                            )
                            retry_instructions = f"""Process ALL {len(chunk_df)} rows in the INPUT JSON. Output a JSON object with a "data" array. Each row with valid POD and rate → 2 records (20ft and 40ft). Minimum {expected_min_records} records. Return ONLY valid JSON."""
                            retry_result = await self._extract_from_text_content(
                                chunk_text,
                                json_schema,
                                retry_instructions,
                                root_key,
                                f"{filename}_{sheet_name}_chunk_{chunk_idx + 1}_retry"
                            )
                            if isinstance(retry_result, dict):
                                # Extract retry usage_metadata
                                retry_usage_metadata = retry_result.get("usage_metadata")
                                if not retry_usage_metadata and "extraction_metadata" in retry_result:
                                    retry_usage_metadata = retry_result.get("extraction_metadata", {}).get("usage_metadata")

                                for prop_name in [root_key, "data", "rows", "items"]:
                                    if prop_name and prop_name in retry_result and isinstance(retry_result[prop_name], list):
                                        retry_data = retry_result[prop_name]
                                        if len(retry_data) > len(chunk_data):
                                            chunk_data = retry_data
                                            # Use retry usage_metadata if retry was successful
                                            if retry_usage_metadata:
                                                chunk_usage_metadata = retry_usage_metadata
                                            self.logger.info(f"✅ Chunk {chunk_idx + 1} retry: {len(chunk_data)} records")
                                        break
                        
                        self.logger.info(
                            f"✅ Chunk {chunk_idx + 1} complete: {len(chunk_data)} records extracted"
                        )

                        # Trigger Step Functions for this chunk if orchestration is enabled
                        if orchestration_config and orchestration_config.get("orchestration") == "aws":
                            try:
                                # Get model name for metering
                                model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
                                
                                # Prepare metering for this chunk
                                chunk_metering = {
                                    "prompt_tokens": 0,
                                    "completion_tokens": 0,
                                    "total_tokens": 0,
                                    "model": model_name
                                }
                                
                                if chunk_usage_metadata:
                                    if hasattr(chunk_usage_metadata, 'prompt_token_count'):
                                        chunk_metering["prompt_tokens"] = getattr(chunk_usage_metadata, 'prompt_token_count', 0)
                                    elif hasattr(chunk_usage_metadata, 'prompt_tokens'):
                                        chunk_metering["prompt_tokens"] = getattr(chunk_usage_metadata, 'prompt_tokens', 0)
                                        
                                    if hasattr(chunk_usage_metadata, 'candidates_token_count'):
                                        chunk_metering["completion_tokens"] = getattr(chunk_usage_metadata, 'candidates_token_count', 0)
                                    elif hasattr(chunk_usage_metadata, 'completion_tokens'):
                                        chunk_metering["completion_tokens"] = getattr(chunk_usage_metadata, 'completion_tokens', 0)
                                        
                                    if hasattr(chunk_usage_metadata, 'total_token_count'):
                                        chunk_metering["total_tokens"] = getattr(chunk_usage_metadata, 'total_token_count', 0)
                                    elif hasattr(chunk_usage_metadata, 'total_tokens'):
                                        chunk_metering["total_tokens"] = getattr(chunk_usage_metadata, 'total_tokens', 0)

                                # Prepare input data for Step Functions (replicating API_GATEWAY structure)
                                chunk_payload = {
                                    "user_input": orchestration_config.get("user_input", {}),
                                    "extraction_result": chunk_data,
                                    "status_code": 200,
                                    "message": f"Chunk {chunk_idx + 1}/{total_chunks_sheet} extracted successfully",
                                    "metering": chunk_metering,
                                    "extraction_done": False,
                                    "chunk_metadata": {
                                        "chunk_index": chunk_idx + 1,
                                        "total_chunks": total_chunks_sheet,
                                        "start_row": start_row,
                                        "end_row": end_row,
                                        "sheet_name": sheet_name,
                                        "is_incremental": True
                                    }
                                }
                                
                                # Assign extraction_id if available to link results
                                extraction_id = orchestration_config.get("extraction_id")
                                execution_name = None
                                if extraction_id:
                                    execution_name = f"{extraction_id}-chunk-{chunk_idx + 1}"
                                
                                self.logger.info(f"🚀 Triggering Step Functions for chunk {chunk_idx + 1}/{total_chunks_sheet}")
                                await asyncio.get_event_loop().run_in_executor(
                                    None,
                                    self.trigger_step_functions_execution,
                                    orchestration_config.get("step_function_arn"),
                                    chunk_payload,
                                    execution_name,
                                    orchestration_config.get("aws_region"),
                                    orchestration_config.get("aws_access_key_id"),
                                    orchestration_config.get("aws_secret_access_key")
                                )
                            except Exception as sf_err:
                                self.logger.error(f"⚠️ Failed to trigger Step Functions for chunk {chunk_idx + 1}: {sf_err}")
                                # Don't raise, we want to continue extraction even if Step Functions trigger fails

                        return {"data": chunk_data, "usage_metadata": chunk_usage_metadata}
                    except Exception as e:
                        self.logger.error(f"❌ Chunk {chunk_idx + 1} failed: {e}", exc_info=True)
                        raise
            
            self.logger.info(
                f"🚀 Sheet '{main_sheet}': parallel processing {len(chunks)} chunks, "
                f"max {max_concurrent} concurrent"
            )
            tasks = [process_chunk_with_limit(chunk) for chunk in chunks]
            chunk_results = await asyncio.gather(*tasks, return_exceptions=True)
            for idx, res in enumerate(chunk_results):
                if isinstance(res, Exception):
                    self.logger.error(f"❌ Chunk {idx + 1} raised exception: {res}")
                    failed_chunks_all += 1
                elif isinstance(res, dict) and "data" in res:
                    # Extract data and usage_metadata from chunk result
                    chunk_data = res.get("data", [])
                    chunk_usage = res.get("usage_metadata")

                    all_results.extend(chunk_data)

                    # Aggregate usage metadata
                    if chunk_usage:
                        # Handle Google Gemini usage_metadata object
                        if hasattr(chunk_usage, 'prompt_token_count'):
                            total_prompt_tokens += getattr(chunk_usage, 'prompt_token_count', 0) or 0
                        elif hasattr(chunk_usage, 'prompt_tokens'):
                            total_prompt_tokens += getattr(chunk_usage, 'prompt_tokens', 0) or 0

                        if hasattr(chunk_usage, 'candidates_token_count'):
                            total_completion_tokens += getattr(chunk_usage, 'candidates_token_count', 0) or 0
                        elif hasattr(chunk_usage, 'completion_tokens'):
                            total_completion_tokens += getattr(chunk_usage, 'completion_tokens', 0) or 0

                        if hasattr(chunk_usage, 'total_token_count'):
                            total_tokens += getattr(chunk_usage, 'total_token_count', 0) or 0
                        elif hasattr(chunk_usage, 'total_tokens'):
                            total_tokens += getattr(chunk_usage, 'total_tokens', 0) or 0
                elif isinstance(res, list):
                    # Backward compatibility: if it's a list, just extend
                    all_results.extend(res)
                else:
                    self.logger.warning(f"⚠️ Chunk {idx + 1} returned unexpected type: {type(res)}")

            # After all parallel chunks are done, send a final completion signal to Step Functions
            if orchestration_config and orchestration_config.get("orchestration") == "aws":
                try:
                    model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
                    completion_payload = {
                        "user_input": orchestration_config.get("user_input", {}),
                        "extraction_result": None,
                        "status_code": 200,
                        "message": f"All {total_chunks_all} chunks extracted successfully",
                        "metering": {
                            "prompt_tokens": total_prompt_tokens,
                            "completion_tokens": total_completion_tokens,
                            "total_tokens": total_tokens,
                            "model": model_name
                        },
                        "extraction_done": True,
                        "chunk_metadata": {
                            "total_chunks": total_chunks_all,
                            "is_completion_signal": True
                        }
                    }
                    extraction_id = orchestration_config.get("extraction_id")
                    execution_name = f"{extraction_id}-done" if extraction_id else None
                    self.logger.info(f"🏁 Triggering Step Functions completion signal (all {total_chunks_all} chunks done)")
                    await asyncio.get_event_loop().run_in_executor(
                        None,
                        self.trigger_step_functions_execution,
                        orchestration_config.get("step_function_arn"),
                        completion_payload,
                        execution_name,
                        orchestration_config.get("aws_region"),
                        orchestration_config.get("aws_access_key_id"),
                        orchestration_config.get("aws_secret_access_key")
                    )
                except Exception as sf_err:
                    self.logger.error(f"⚠️ Failed to trigger Step Functions completion signal: {sf_err}")
        
        processing_time = time.time() - start_time
        self.logger.info(
            f"⏱️  All sheets complete in {processing_time:.1f}s - "
            f"{len(all_results)} records from {total_rows_all} rows "
            f"({failed_chunks_all} failed chunks)"
        )
        
        array_key = root_key if root_key else "data"
        result = {
            "document_type": "fcl_rate_sheet",
            "confidence": 0.95 if failed_chunks_all == 0 else 0.85,
            "extraction_metadata": {
                "processing_method": "parallel_chunked_extraction",
                "sheets_processed": sheet_names,
                "total_rows": total_rows_all,
                "chunks_processed": total_chunks_all,
                "chunks_failed": failed_chunks_all,
                "chunk_size": chunk_size,
                "max_concurrent": max_concurrent,
                "processing_time_seconds": round(processing_time, 2),
                "total_records": len(all_results)
            },
            array_key: all_results,
            "missing_fields": [],
            "validation_errors": [] if failed_chunks_all == 0 else [
                {
                    "code": "incomplete_extraction",
                    "message": f"{failed_chunks_all} chunks failed to process. Results may be incomplete."
                }
            ]
        }

        # Add aggregated usage_metadata if we have token data
        if total_tokens > 0 or total_prompt_tokens > 0 or total_completion_tokens > 0:
            # Create a simple dict with the aggregated token counts
            aggregated_usage = {
                "prompt_token_count": total_prompt_tokens,
                "candidates_token_count": total_completion_tokens,
                "total_token_count": total_tokens
            }
            result["extraction_metadata"]["usage_metadata"] = aggregated_usage
            result["usage_metadata"] = aggregated_usage
            self.logger.info(
                f"📊 Aggregated usage across {total_chunks_all} chunks: "
                f"prompt={total_prompt_tokens}, completion={total_completion_tokens}, total={total_tokens}"
            )
        
        self.logger.info(f"✅ Returning parallel extraction result with {len(all_results)} records")
        return result
  
    async def _extract_from_xlsx(
        self,
        file_info: Dict[str, Any],
        json_schema: Optional[Dict[str, Any]] = None,
        instructions: Optional[str] = None,
        root_key: Optional[str] = None,
        orchestration_config: Optional[Dict[str, Any]] = None
        ) -> Dict[str, Any]:
        """
        Extract from XLSX - extract data and use text-based Gemini API.
        
        Raises:
            RuntimeError: If pandas/openpyxl is not installed
            ValueError: If file is corrupted or too large
        """
        filename = file_info.get("filename", "document.xlsx")
        file_bytes = file_info.get("file_bytes")
        
        if not file_bytes:
            raise ValueError("No file_bytes available for XLSX processing")
        
        if not HAS_PANDAS:
            raise RuntimeError(
                "pandas library not available. Install with: pip install pandas openpyxl xlrd"
            )
        
        self.logger.info(f"📊 Processing XLSX: {filename}")
        
        try:
            # Extract data from Excel
            excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
        except Exception as e:
            error_msg = str(e).lower()
            if "encrypted" in error_msg or "password" in error_msg:
                raise ValueError(
                    "Excel file appears to be password-protected or encrypted. "
                    "Please provide an unencrypted document."
                ) from e
            elif "corrupt" in error_msg or "invalid" in error_msg or "not a valid" in error_msg:
                raise ValueError(
                    f"Excel file appears to be corrupted or invalid: {e}"
                ) from e
            else:
                raise ValueError(
                    f"Failed to read Excel file. The file may be corrupted or in an unsupported format: {e}"
                ) from e
        
        text_content = f"Excel File: {filename}\n\n"
        text_content += f"Total Sheets: {len(excel_file.sheet_names)}\n"
        text_content += f"Sheet Names: {', '.join(excel_file.sheet_names)}\n\n"
        
        try:
            for sheet_name in excel_file.sheet_names:
                # Try reading with header first, fallback to no header if that fails
                try:
                    df = pd.read_excel(excel_file, sheet_name=sheet_name)
                except Exception:
                    # If reading with header fails, try without
                    df = pd.read_excel(excel_file, sheet_name=sheet_name, header=None)
                
                # Check row count and truncate if too large
                if len(df) > self.MAX_EXCEL_ROWS:
                    self.logger.warning(
                        f"Excel sheet '{sheet_name}' has {len(df)} rows, truncating to "
                        f"{self.MAX_EXCEL_ROWS} rows"
                    )
                    df = df.head(self.MAX_EXCEL_ROWS)
                    text_content += f"\n{'='*80}\n"
                    text_content += f"Sheet Name: {sheet_name} (truncated to {self.MAX_EXCEL_ROWS} rows)\n"
                    text_content += f"{'='*80}\n"
                else:
                    text_content += f"\n{'='*80}\n"
                    text_content += f"Sheet Name: {sheet_name}\n"
                    text_content += f"Rows: {len(df)}, Columns: {len(df.columns)}\n"
                    text_content += f"{'='*80}\n"
                
                # Convert to JSON format (IMPROVED: structured data instead of text table)
                df_json = df.to_json(orient='records', indent=2)
                self.logger.info(f"📄 Excel to JSON conversion for sheet '{sheet_name}':\n{df_json}")
                text_content += df_json + "\n\n"
                
                self.logger.info(f"📊 Extracted sheet '{sheet_name}': {len(df)} rows, {len(df.columns)} columns")
        except Exception as e:
            raise ValueError(
                f"Failed to extract data from Excel sheets: {e}"
            ) from e
        
        if not text_content.strip() or text_content.strip() == f"Excel File: {filename}":
            raise ValueError(
                "Excel file appears to be empty or contains no extractable data"
            )

        # Check if we should use chunked processing
        should_chunk = False
        use_parallel = False
        chunk_size = 8  # Optimized for complex nested schemas (reduced from 15)
        max_concurrent = 4  # Default concurrency
        main_sheet_rows = 0
        array_property_name = None

        # Find main data sheet and count rows
        main_sheet_name = self._find_main_sheet(excel_file)
        try:
            df_temp = pd.read_excel(excel_file, sheet_name=main_sheet_name)
            main_sheet_rows = len(df_temp)
        except Exception as e:
            self.logger.warning(f"Could not determine main sheet rows: {e}")

        self.logger.info(f"📊 Main sheet '{main_sheet_name}': {main_sheet_rows} rows")

        # Detect if schema expects array structure
        is_array_schema, array_property_name = self._detect_array_schema_structure(json_schema)
        
        if is_array_schema:
            self.logger.info(f"✅ Array schema detected: property='{array_property_name}'")
        
        # For small files, check if we can process without chunking
        # IMPORTANT: Complex nested schemas (like freight rates) require chunking even for small files
        # Single-pass often gets truncated due to large output size
        estimated_content_size = len(text_content)
        
        # Estimate required output tokens based on schema complexity
        tokens_per_row = self._estimate_output_tokens_per_row(json_schema)
        estimated_output_tokens = main_sheet_rows * tokens_per_row
        
        # Get model's max output limit
        default_model = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
        model_max_output = self.MODEL_MAX_OUTPUT_TOKENS.get(default_model, 8192)
        
        # Only use single-pass if:
        # 1. Very small file (≤15 rows)
        # 2. Simple schema (≤1000 tokens per row)
        # 3. Estimated output fits comfortably within model limits (with 50% safety margin)
        can_process_without_chunking = (
            main_sheet_rows <= 15 and 
            estimated_content_size < 50000 and  # ~50KB of text content
            tokens_per_row <= 1000 and  # Simple schema
            estimated_output_tokens < (model_max_output * 0.5) and  # 50% safety margin
            json_schema and is_array_schema
        )
        
        if can_process_without_chunking:
            self.logger.info(
                f"⚡ Small simple file detected ({main_sheet_rows} rows, {estimated_content_size} chars, "
                f"~{tokens_per_row} tokens/row) - using single-pass extraction"
            )
            # Use standard text extraction for small files - much faster
            return await self._extract_from_text_content(text_content, json_schema, instructions, root_key, filename)
        elif main_sheet_rows <= 50 and estimated_output_tokens > model_max_output:
            self.logger.warning(
                f"⚠️ File size ({main_sheet_rows} rows) suggests single-pass, but schema complexity "
                f"({tokens_per_row} tokens/row, ~{estimated_output_tokens} total tokens) requires chunking. "
                f"Model limit: {model_max_output} tokens. Using chunked extraction."
            )
        
        # Decide on extraction strategy based on schema and row count
        # FIXED: Enable chunking for any schema when rows > 15, not just array schemas
        if json_schema and main_sheet_rows > 15:
            should_chunk = True
            
            # Calculate optimal chunk size based on schema complexity and token limits
            # This ensures each chunk's output fits within the model's max_output_tokens
            default_model = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
            max_output_for_model = self.MODEL_MAX_OUTPUT_TOKENS.get(default_model, 8192)
            
            # Check for manual chunk_size override via environment variable
            # CAP: Excel extraction caps at 25 rows per chunk to avoid output truncation (0 records)
            EXCEL_CHUNK_SIZE_CAP = 25
            env_chunk_size = os.getenv("GEMINI_CHUNK_SIZE")
            if env_chunk_size:
                try:
                    chunk_size = int(env_chunk_size)
                    if chunk_size > EXCEL_CHUNK_SIZE_CAP:
                        self.logger.warning(
                            f"⚠️ GEMINI_CHUNK_SIZE={chunk_size} capped to {EXCEL_CHUNK_SIZE_CAP} for Excel extraction "
                            f"(larger chunks cause output truncation → 0 records). Set GEMINI_CHUNK_SIZE≤{EXCEL_CHUNK_SIZE_CAP} to avoid this."
                        )
                        chunk_size = EXCEL_CHUNK_SIZE_CAP
                    self.logger.info(f"🔧 Using chunk_size from GEMINI_CHUNK_SIZE: {chunk_size}")
                    if chunk_size < 1:
                        self.logger.warning(f"⚠️ Invalid chunk_size {chunk_size}, using calculated value instead")
                        chunk_size = None  # Will calculate below
                except ValueError:
                    self.logger.warning(f"⚠️ Invalid GEMINI_CHUNK_SIZE value '{env_chunk_size}', using calculated value instead")
                    chunk_size = None
            else:
                chunk_size = None
            
            # Calculate dynamic chunk size if not manually set
            if chunk_size is None:
                # Calculate dynamic max_chunk_size based on model capabilities
                # gemini-2.5-pro (65K tokens) can handle much larger chunks than gemini-2.0-flash (8K tokens)
                if max_output_for_model >= 65536:
                    dynamic_max_chunk_size = 25  # Large models can handle 25+ rows per chunk
                elif max_output_for_model >= 16384:
                    dynamic_max_chunk_size = 15  # Medium models: 15 rows
                else:
                    dynamic_max_chunk_size = 10  # Small models: 10 rows
                
                # Calculate dynamic chunk size with model-appropriate limits
                chunk_size = self._calculate_optimal_chunk_size(
                    json_schema=json_schema,
                    model_name=default_model,
                    max_output_tokens=max_output_for_model,
                    max_chunk_size=dynamic_max_chunk_size  # Use model-specific limit
                )
            
            # Determine parallelization strategy based on total rows and chunk count
            expected_chunks = (main_sheet_rows + chunk_size - 1) // chunk_size
            
            # Get max_concurrent from environment or use defaults
            # OPTIMIZED: Higher concurrency for faster processing (Gemini API supports 60+ RPM on paid tiers)
            env_max_concurrent = int(os.getenv("GEMINI_MAX_CONCURRENT", "0"))
            
            # FIXED: Always enable parallel processing when chunking (was only enabled for array schemas)
            # This fixes the 15-minute delay issue where sequential processing was used
            if env_max_concurrent > 0:
                max_concurrent = env_max_concurrent
                use_parallel = True
                self.logger.info(f"🔧 Using environment GEMINI_MAX_CONCURRENT={max_concurrent}")
            elif main_sheet_rows > 100:
                use_parallel = True
                max_concurrent = 20  # Increased from 8 to 20 for large files
            elif main_sheet_rows > 50:
                use_parallel = True
                max_concurrent = 15  # Increased from 8 to 15 for medium files
            elif main_sheet_rows > 30:
                use_parallel = True
                max_concurrent = 12  # Increased from 8 to 12
            elif main_sheet_rows > 15:
                use_parallel = True
                max_concurrent = 10  # Enable parallel even for smaller files
            else:
                # For very small files (≤15 rows), use parallel with lower concurrency
                use_parallel = True
                max_concurrent = 5
            
            self.logger.info(
                f"📋 Dataset strategy: {main_sheet_rows} rows → "
                f"{'PARALLEL' if use_parallel else 'SEQUENTIAL'} chunked processing "
                f"(chunk_size: {chunk_size} rows [dynamically calculated], "
                f"expected_chunks: {expected_chunks}, array_property: '{array_property_name}')"
            )
        else:
            if not is_array_schema and main_sheet_rows > 25:
                self.logger.warning(
                    f"⚠️ Large dataset ({main_sheet_rows} rows) but schema is not array type. "
                    f"Consider using array schema with '{array_property_name or 'rows'}' property for better performance."
                )
            self.logger.info(f"📋 Using standard extraction (rows: {main_sheet_rows}, is_array_schema: {is_array_schema})")

        # Route to appropriate extraction method
        # OPTIMIZED: Always use parallel processing when chunking (removed sequential fallback for better performance)
        if should_chunk:
            # Always use parallel processing - no sequential fallback
            # Ensure max_concurrent is set (use 15 as better default for Gemini API)
            if not use_parallel or max_concurrent < 10:
                max_concurrent = 15  # OPTIMIZED: Better default for Gemini API (was 10)
                use_parallel = True
            
            expected_chunks = (main_sheet_rows + chunk_size - 1) // chunk_size
            self.logger.info(f"🚀 Starting PARALLEL chunked extraction: {expected_chunks} chunks (chunk_size={chunk_size}, max_concurrent={max_concurrent})")
            result = await self._extract_from_xlsx_chunked_parallel(
                file_info, json_schema, instructions, array_property_name or root_key, chunk_size, max_concurrent, orchestration_config
            )
            if result is None:
                self.logger.error("❌ Parallel chunked extraction returned None")
                raise RuntimeError("Parallel chunked extraction returned None - this indicates a critical failure")
            return result
        else:
            # Use standard text-based extraction for smaller datasets
            self.logger.info(f"📝 Using standard text extraction (no chunking)")
            result = await self._extract_from_text_content(text_content, json_schema, instructions, root_key, filename)
            if result is None:
                self.logger.error("❌ Standard text extraction returned None")
                raise RuntimeError("Standard text extraction returned None - this indicates a critical failure")
            return result
    
    def _is_retryable_error(self, error_str: str) -> bool:
        """Check if error is retryable (DRY helper for error handling)."""
        error_lower = error_str.lower()
        retryable_keywords = [
            'rate limit', '429', 'quota', '503', 'service unavailable',
            'timeout', 'connection', 'network', 'temporary', '502', '504'
        ]
        return any(keyword in error_lower for keyword in retryable_keywords)
    
    def _handle_api_key_error(self, error_str: str, error: Exception) -> ValueError:
        """Handle API key errors consistently (DRY helper)."""
        self.logger.error(f"❌ Invalid API key: {error}")
        raise ValueError(
            "Invalid Google Gemini API key. Please check your GOOGLE_API_KEY in .env file."
        ) from error

    async def _handle_model_error_with_fallback_async(
        self, 
        model_error: Exception, 
        model_name: str, 
        generation_config: Dict[str, Any],
        prompt: str,
        root_key: Optional[str]
        ) -> Optional[Any]:
        """Handle model errors with automatic fallback (async version, DRY helper)."""
        error_str = str(model_error).lower()
        
        # Check if it's a model not found error
        if not any(keyword in error_str for keyword in ["not found", "404", "not supported", "models/"]):
            return None  # Not a model error, let caller handle it
        
        self.logger.error(f"❌ Model '{model_name}' not available: {model_error}")
        
        # Try fallback to gemini-2.0-flash if requested model doesn't work
        if model_name != "gemini-2.0-flash":
            self.logger.warning(f"⚠️ Attempting automatic fallback to 'gemini-2.0-flash'...")
            try:
                fallback_model = self.gemini_client.GenerativeModel("gemini-2.0-flash", generation_config=generation_config)
                loop = asyncio.get_event_loop()
                gemini_timeout = int(os.getenv("GEMINI_API_TIMEOUT", "300"))  # 5 minutes default
                response = await asyncio.wait_for(
                    loop.run_in_executor(self.executor, fallback_model.generate_content, prompt),
                    timeout=gemini_timeout
                )
                response_text = response.text
                self.logger.info(f"✅ Fallback model 'gemini-2.0-flash' succeeded")
                extraction_result = self._parse_json_response(response_text, root_key)
                
                # Extract usage_metadata from fallback response
                if hasattr(response, 'usage_metadata') and isinstance(extraction_result, dict):
                    usage_metadata = response.usage_metadata
                    if "extraction_metadata" not in extraction_result:
                        extraction_result["extraction_metadata"] = {}
                    extraction_result["extraction_metadata"]["usage_metadata"] = usage_metadata
                    extraction_result["usage_metadata"] = usage_metadata
                    self.logger.debug(f"📊 Extracted usage_metadata from async fallback response")
                
                return extraction_result
            except Exception as fallback_error:
                self.logger.error(f"❌ Fallback model also failed: {fallback_error}")
        
        raise ValueError(
            f"Model '{model_name}' is not available or not supported for this API version. "
            f"Available models for v1beta API: 'gemini-2.0-flash' (recommended), 'gemini-2.5-pro', 'gemini-2.0-flash-exp'. "
            f"Set DOCUMENT_EXTRACTION_MODEL environment variable to change the model. "
            f"Check available models at: https://ai.google.dev/gemini-api/docs/models. "
            f"Error: {model_error}"
        ) from model_error
    
    def _handle_model_error_with_fallback(
        self, 
        model_error: Exception, 
        model_name: str, 
        generation_config: Dict[str, Any],
        document_part: Any,
        prompt: str,
        root_key: Optional[str]
        ) -> Optional[Any]:
        """Handle model errors with automatic fallback (sync version, DRY helper)."""
        error_str = str(model_error).lower()
        
        # Check if it's a model not found error
        if not any(keyword in error_str for keyword in ["not found", "404", "not supported", "models/"]):
            return None  # Not a model error, let caller handle it
        
        self.logger.error(f"❌ Model '{model_name}' not available: {model_error}")
        
        # Try fallback to gemini-2.0-flash if requested model doesn't work
        if model_name != "gemini-2.0-flash":
            self.logger.warning(f"⚠️ Attempting automatic fallback to 'gemini-2.0-flash'...")
            try:
                fallback_model = self.gemini_client.GenerativeModel("gemini-2.0-flash", generation_config=generation_config)
                response = fallback_model.generate_content([document_part, prompt])
                response_text = response.text
                self.logger.info(f"✅ Fallback model 'gemini-2.0-flash' succeeded")
                extraction_result = self._parse_json_response(response_text, root_key)
                
                # Extract usage_metadata from fallback response
                if hasattr(response, 'usage_metadata') and isinstance(extraction_result, dict):
                    usage_metadata = response.usage_metadata
                    if "extraction_metadata" not in extraction_result:
                        extraction_result["extraction_metadata"] = {}
                    extraction_result["extraction_metadata"]["usage_metadata"] = usage_metadata
                    extraction_result["usage_metadata"] = usage_metadata
                    self.logger.debug(f"📊 Extracted usage_metadata from fallback response")
                
                return extraction_result
            except Exception as fallback_error:
                self.logger.error(f"❌ Fallback model also failed: {fallback_error}")
        
        raise ValueError(
            f"Model '{model_name}' is not available or not supported for this API version. "
            f"Available models for v1beta API: 'gemini-2.0-flash' (recommended), 'gemini-2.5-pro', 'gemini-2.0-flash-exp'. "
            f"Set DOCUMENT_EXTRACTION_MODEL environment variable to change the model. "
            f"Check available models at: https://ai.google.dev/gemini-api/docs/models. "
            f"Error: {model_error}"
        ) from model_error
    
    def _find_matching_bracket(self, text: str, start_pos: int, open_char: str = '[', close_char: str = ']') -> Optional[int]:
        """Find matching closing bracket/brace position (DRY helper for JSON parsing)."""
        count = 0
        in_string = False
        escape_next = False
        
        for i in range(start_pos, len(text)):
            char = text[i]
            
            if escape_next:
                escape_next = False
                continue
            
            if char == '\\':
                escape_next = True
                continue
            
            if char == '"' and not escape_next:
                in_string = not in_string
                continue
            
            if not in_string:
                if char == open_char:
                    count += 1
                elif char == close_char:
                    count -= 1
                    if count == 0:
                        return i + 1
        
        return None  # No matching bracket found
    
    def _extract_json_from_text(self, response_text: str) -> Optional[str]:
        """Extract JSON string from response text using multiple strategies (DRY helper)."""
        import re
        
        # Strategy 1: JSON in markdown code blocks (most common)
        json_match = re.search(r'```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```', response_text, re.DOTALL)
        if json_match:
            self.logger.debug(f"📋 Extracted JSON from markdown code block")
            return json_match.group(1)
        
        # Strategy 2: Find JSON by looking for array or object start
        bracket_start = response_text.find('[')
        brace_start = response_text.find('{')
        
        # Prefer array if both found and array comes first
        if bracket_start != -1 and (brace_start == -1 or bracket_start < brace_start):
            bracket_end = self._find_matching_bracket(response_text, bracket_start, '[', ']')
            if bracket_end:
                return response_text[bracket_start:bracket_end]
            # Fallback regex
            json_match = re.search(r'(\[.*?\])', response_text, re.DOTALL)
            return json_match.group(1) if json_match else None
        
        if brace_start != -1:
            brace_end = self._find_matching_bracket(response_text, brace_start, '{', '}')
            if brace_end:
                return response_text[brace_start:brace_end]
            # Fallback regex
            json_match = re.search(r'(\{.*\})', response_text, re.DOTALL)
            return json_match.group(1) if json_match else None
        
        return None
    
    def _parse_json_response(
        self,
        response_text: str,
        root_key: Optional[str] = None
        ) -> Union[Dict[str, Any], List[Any]]:
        """
        Parse JSON from LLM response text with robust error handling.
        Supports both JSON objects and arrays.
        
        Args:  
            response_text: Response text from LLM
            root_key: Expected root key name
            
        Returns:
            Parsed JSON dictionary or list
            
        Raises:
            ValueError: If no valid JSON can be extracted or parsed
        """
        if not response_text or not response_text.strip():
            raise ValueError("LLM response is empty - no content to parse")
        
        # Extract JSON string using helper method (DRY)
        json_str = self._extract_json_from_text(response_text)
        
        if json_str is None:
            raise ValueError(
                "No valid JSON found in LLM response. "
                "The model may have returned an explanation instead of JSON. "
                f"Response preview: {response_text[:200]}..."
            )
        
        # Clean up JSON string (remove trailing commas, etc.)
        json_str = json_str.strip()
        
        # Try to parse JSON
        try:
            result = json.loads(json_str)
            # Log what type we got for debugging
            if isinstance(result, list):
                self.logger.debug(f"✅ Parsed JSON array with {len(result)} items")
            elif isinstance(result, dict):
                self.logger.debug(f"✅ Parsed JSON object with keys: {list(result.keys())[:5]}")
        except json.JSONDecodeError as e:
            # Try to fix common JSON issues
            json_str_fixed = self._repair_json(json_str, e)
            
            try:
                result = json.loads(json_str_fixed)
                self.logger.info("✅ Successfully repaired malformed JSON")
            except json.JSONDecodeError as e2:
                # Log detailed error information
                error_pos = getattr(e2, 'pos', None)
                error_line = getattr(e2, 'lineno', None)
                error_col = getattr(e2, 'colno', None)
                
                self.logger.error(f"❌ JSON parsing failed after repair attempts")
                self.logger.error(f"Error: {e2}")
                if error_pos:
                    self.logger.error(f"Error position: {error_pos} (line {error_line}, col {error_col})")
                    # Show context around the error
                    start = max(0, error_pos - 100)
                    end = min(len(json_str_fixed), error_pos + 100)
                    self.logger.error(f"Context around error: ...{json_str_fixed[start:end]}...")
                
                # Try one more time with aggressive truncation repair
                try:
                    result = self._repair_truncated_json(json_str_fixed, error_pos)
                    self.logger.warning("⚠️ Applied aggressive truncation repair - some data may be incomplete")
                    # Success! Continue to validation below
                except Exception as repair_error:
                    self.logger.error(f"❌ Truncation repair failed: {repair_error}")
                    self.logger.error(f"JSON string length: {len(json_str_fixed)}")
                    self.logger.error(f"JSON string (first 1000 chars): {json_str_fixed[:1000]}")
                    self.logger.error(f"JSON string (last 1000 chars): {json_str_fixed[-1000:]}")
                    
                    # Check if response seems truncated (handle both arrays and objects)
                    json_str_trimmed = json_str_fixed.rstrip()
                    is_likely_truncated = (
                        error_pos and error_pos > len(json_str_fixed) * 0.9 or
                        json_str_trimmed.endswith(',') or
                        json_str_fixed.count('{') > json_str_fixed.count('}') or
                        json_str_fixed.count('[') > json_str_fixed.count(']')
                    )
                    
                    error_msg = (
                        f"LLM returned invalid JSON that could not be parsed: {e2}. "
                        f"Error at position {error_pos} (line {error_line}, column {error_col}). "
                    )
                    
                    if is_likely_truncated:
                        model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
                        error_msg += (
                            "The response appears to be truncated, likely due to output token limits. "
                            f"Current model: {model_name}. "
                            "SOLUTION: Use a model with higher output limits (e.g., gemini-2.0-flash or gemini-2.5-pro) "
                            "by setting DEFAULT_MODEL environment variable. "
                            "Check available models at: https://ai.google.dev/gemini-api/docs/models. "
                            "Alternatively, reduce the amount of data to extract or break the extraction into smaller chunks."
                        )
                    else:
                        error_msg += "The response may be truncated or malformed."
                    
                    # Try one last time with the improved repair logic
                    try:
                        result = self._repair_truncated_json(json_str_fixed, error_pos)
                        self.logger.warning("⚠️ Successfully extracted partial data after aggressive repair")
                        return result
                    except Exception as repair_exc:
                        # Log the repair failure for debugging
                        self.logger.debug(f"🔧 Truncation repair attempt failed: {repair_exc}")
                        # Try one more time with the original json_str (before _repair_json modifications)
                        try:
                            result = self._repair_truncated_json(json_str, error_pos)
                            self.logger.warning("⚠️ Successfully extracted partial data using original JSON string")
                            return result
                        except Exception:
                            # If repair still fails, raise the error with helpful message
                            raise ValueError(error_msg) from e2
        
        # Validate result is a dictionary or list (both are valid JSON)
        if not isinstance(result, (dict, list)):
            raise ValueError(
                f"LLM response is not valid JSON. Got {type(result).__name__} instead. "
                "Expected a dictionary/object or array/list structure."
            )
        
        return result
    
    def _repair_json(self, json_str: str, error: json.JSONDecodeError) -> str:
        """
        Attempt to repair common JSON issues.
        
        Args:
            json_str: The JSON string to repair
            error: The JSONDecodeError that occurred
            
        Returns:
            Repaired JSON string
        """
        # Remove trailing commas
        json_str = re.sub(r',\s*}', '}', json_str)
        json_str = re.sub(r',\s*]', ']', json_str)
        
        # Fix unclosed strings (common in truncated JSON)
        # Count quotes and if odd, try to close the last string
        quote_count = json_str.count('"') - json_str.count('\\"')
        if quote_count % 2 != 0:
            # Find the last unclosed quote and try to close it
            last_quote_pos = json_str.rfind('"')
            if last_quote_pos > 0:
                # Check if it's escaped
                if last_quote_pos > 0 and json_str[last_quote_pos - 1] != '\\':
                    # Try to find where the string should end
                    # Look for common patterns after the quote
                    after_quote = json_str[last_quote_pos + 1:].strip()
                    if not after_quote or after_quote[0] not in [':', ',', '}', ']']:
                        # String might be unclosed, try to close it
                        json_str = json_str[:last_quote_pos + 1] + '"' + json_str[last_quote_pos + 1:]
        
        # Fix missing commas between objects/arrays
        json_str = re.sub(r'}\s*{', '},{', json_str)
        json_str = re.sub(r']\s*\[', '],[', json_str)
        json_str = re.sub(r'}\s*\[', '},[', json_str)
        json_str = re.sub(r']\s*{', '],{', json_str)
        
        # Fix unclosed brackets/braces at the end (truncation)
        open_braces = json_str.count('{') - json_str.count('}')
        open_brackets = json_str.count('[') - json_str.count(']')
        
        # Close unclosed structures
        json_str += '}' * open_braces
        json_str += ']' * open_brackets
        
        return json_str
    
    def _extract_partial_data_from_truncated_response(
        self,
        response_text: str,
        json_schema: Optional[Dict[str, Any]] = None,
        root_key: Optional[str] = None
        ) -> Optional[Dict[str, Any]]:
        """
        Attempt to extract partial data from a truncated response.
        
        Args:
            response_text: The truncated response text
            json_schema: Optional JSON schema to guide extraction
            root_key: Optional root key name
            
        Returns:
            Partial extraction result or None if extraction fails
        """
        import re
        
        try:
            # Try to extract JSON from markdown code blocks first
            json_match = re.search(r'```(?:json)?\s*(\{.*)', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Find first opening brace
                brace_start = response_text.find('{')
                if brace_start == -1:
                    return None
                json_str = response_text[brace_start:]
            
            # Try the repair logic
            error_pos = len(json_str)
            try:
                result = self._repair_truncated_json(json_str, error_pos)
                return result
            except Exception:
                # If repair fails, try to extract at least metadata
                metadata_match = re.search(r'"metadata"\s*:\s*\{[^}]*\}', json_str, re.DOTALL)
                doc_type_match = re.search(r'"document_type"\s*:\s*"[^"]*"', json_str)
                
                if metadata_match or doc_type_match:
                    minimal_json = '{'
                    if doc_type_match:
                        minimal_json += doc_type_match.group(0) + ','
                    if metadata_match:
                        minimal_json += metadata_match.group(0) + ','
                    minimal_json = minimal_json.rstrip(',') + '}'
                    try:
                        result = json.loads(minimal_json)
                        result["rows"] = []  # Empty rows array
                        return result
                    except json.JSONDecodeError:
                        pass
            
            return None
        except Exception as e:
            self.logger.error(f"Failed to extract partial data: {e}")
            return None
    
    def _repair_truncated_json(self, json_str: str, error_pos: Optional[int] = None) -> Union[Dict[str, Any], List[Any]]:
        """
        Attempt to repair truncated JSON by closing incomplete structures.
        Handles both direct arrays and objects with nested arrays.
        Improved to handle truncation mid-string.
        
        Args:
            json_str: The JSON string to repair
            error_pos: Position where the error occurred
            
        Returns:
            Parsed JSON dictionary or list (may be incomplete)
        """
        if error_pos is None:
            error_pos = len(json_str)
        
        # Strategy: Find the last complete object by scanning character by character
        # This is more reliable than regex for nested structures
        
        truncated = json_str[:error_pos]
        
        # Check if it's a direct array (starts with [)
        if truncated.strip().startswith('['):
            # Direct array - extract complete objects from array
            array_start = truncated.find('[')
            array_content = truncated[array_start + 1:]  # Skip the opening [
            
            # Scan to find complete objects, handling truncated strings
            brace_depth = 0
            bracket_depth = 0  # We're at the root array level
            in_string = False
            escape_next = False
            last_complete_obj_end = -1
            last_complete_obj_start = -1
            obj_starts = []
            string_start_pos = -1
            
            for i, char in enumerate(array_content):
                if escape_next:
                    escape_next = False
                    continue
                
                if char == '\\':
                    escape_next = True
                    continue
                
                if char == '"' and not escape_next:
                    if not in_string:
                        string_start_pos = i
                    in_string = not in_string
                    continue
                
                if not in_string:
                    if char == '{':
                        if brace_depth == 0:
                            obj_starts.append(i)
                            last_complete_obj_start = i
                        brace_depth += 1
                    elif char == '}':
                        brace_depth -= 1
                        if brace_depth == 0:
                            # Found a complete object
                            last_complete_obj_end = i + 1
                    elif char == '[':
                        bracket_depth += 1
                    elif char == ']':
                        bracket_depth -= 1
                        if bracket_depth < 0:
                            # End of root array
                            break
            
            # If we're still in a string at the end, we have a truncated string
            # Backtrack to the last complete object
            if in_string:
                # We have a truncated string - find where it started
                # Scan backwards from the end to find the opening quote
                string_start_idx = -1
                for i in range(len(array_content) - 1, -1, -1):
                    if array_content[i] == '"':
                        # Check if it's escaped
                        escape_count = 0
                        j = i - 1
                        while j >= 0 and array_content[j] == '\\':
                            escape_count += 1
                            j -= 1
                        if escape_count % 2 == 0:  # Not escaped
                            string_start_idx = i
                            break
                
                # If we found the string start and it's after the last complete object, use the last complete object
                if string_start_idx > last_complete_obj_end and last_complete_obj_end > 0:
                    # Truncated string is in an incomplete object - use last complete object
                    complete_objs = array_content[:last_complete_obj_end].rstrip().rstrip(',')
                    repaired_json = '[' + complete_objs + ']'
                    
                    try:
                        result = json.loads(repaired_json)
                        obj_count = len([s for s in obj_starts if s < last_complete_obj_end])
                        self.logger.warning(f"⚠️ Successfully repaired truncated array (truncated string detected) - extracted {obj_count} complete objects (truncated at position {error_pos})")
                        return result
                    except json.JSONDecodeError:
                        # Fall through to next attempt
                        pass
                elif last_complete_obj_start > 0 and string_start_idx > last_complete_obj_start:
                    # Truncated string is in the current object - try to extract up to the object start
                    complete_objs = array_content[:last_complete_obj_start].rstrip().rstrip(',')
                    if complete_objs:
                        repaired_json = '[' + complete_objs + ']'
                        try:
                            result = json.loads(repaired_json)
                            obj_count = len([s for s in obj_starts if s < last_complete_obj_start])
                            self.logger.warning(f"⚠️ Successfully repaired truncated array (removed incomplete object with truncated string) - extracted {obj_count} complete objects (truncated at position {error_pos})")
                            return result
                        except json.JSONDecodeError:
                            pass
            elif last_complete_obj_end > 0:
                # Extract complete objects
                complete_objs = array_content[:last_complete_obj_end].rstrip().rstrip(',')
                repaired_json = '[' + complete_objs + ']'
                
                try:
                    result = json.loads(repaired_json)
                    obj_count = len(obj_starts) if obj_starts else complete_objs.count('{')
                    self.logger.warning(f"⚠️ Successfully repaired truncated array - extracted {obj_count} complete objects (truncated at position {error_pos})")
                    return result
                except json.JSONDecodeError:
                    # Fall through to next attempt
                    pass
            elif in_string and last_complete_obj_start > 0:
                # We have a truncated string, but we found at least one object start
                # Try to extract up to the start of the current (incomplete) object
                complete_objs = array_content[:last_complete_obj_start].rstrip().rstrip(',')
                if complete_objs:
                    repaired_json = '[' + complete_objs + ']'
                    try:
                        result = json.loads(repaired_json)
                        obj_count = len([s for s in obj_starts if s < last_complete_obj_start])
                        self.logger.warning(f"⚠️ Successfully repaired truncated array (removed incomplete object) - extracted {obj_count} complete objects (truncated at position {error_pos})")
                        return result
                    except json.JSONDecodeError:
                        pass
        
        # Try to find "rows", "data", or "items" array in object and extract complete items
        array_match = re.search(r'"(?:rows|data|items)"\s*:\s*\[', truncated)
        
        if array_match:
            # Find the start of the array content (e.g. "data": [ or "rows": [)
            array_start = array_match.end() - 1  # Position of '['
            array_content = truncated[array_start:]
            
            # Scan character by character to find all complete item objects
            brace_depth = 0
            bracket_depth = 1  # We're inside the array (already past the opening '[')
            in_string = False
            escape_next = False
            last_complete_row_end = -1
            row_starts = []  # Track where each item starts
            
            for i, char in enumerate(array_content):
                if escape_next:
                    escape_next = False
                    continue
                
                if char == '\\':
                    escape_next = True
                    continue
                
                if char == '"' and not escape_next:
                    in_string = not in_string
                    continue
                
                if not in_string:
                    if char == '{':
                        if brace_depth == 0:
                            row_starts.append(i)
                        brace_depth += 1
                    elif char == '}':
                        brace_depth -= 1
                        if brace_depth == 0 and bracket_depth == 1:
                            # Found a complete row object
                            last_complete_row_end = i + 1
                    elif char == '[':
                        bracket_depth += 1
                    elif char == ']':
                        bracket_depth -= 1
                        if bracket_depth == 0:
                            # End of rows array
                            break
            
            if last_complete_row_end > 0:
                # Extract everything before the array (e.g. {"data": )
                before_array = truncated[:array_start]
                
                # Extract complete items from array
                complete_items = array_content[:last_complete_row_end].rstrip().rstrip(',')
                
                # Count complete items
                row_count = len(row_starts) if row_starts else complete_items.count('{')
                
                # Reconstruct JSON: before_array + complete items + close array + close root
                open_braces_before = before_array.count('{') - before_array.count('}')
                
                repaired_json = before_array + complete_items + ']'
                if open_braces_before > 0:
                    repaired_json += '}' * open_braces_before
                
                try:
                    result = json.loads(repaired_json)
                    self.logger.warning(f"⚠️ Successfully repaired truncated JSON - extracted {row_count} complete rows (truncated at position {error_pos})")
                    return result
                except json.JSONDecodeError:
                    # Fall through to next attempt
                    pass
        
        # Fallback: Try simpler repair - just close unclosed structures
        truncated = json_str[:error_pos].rstrip().rstrip(',')
        
        # First, scan forward to detect if we're in an unclosed string
        in_string = False
        escape_next = False
        last_quote_pos = -1
        
        for i, char in enumerate(truncated):
            if escape_next:
                escape_next = False
                continue
            if char == '\\':
                escape_next = True
                continue
            if char == '"' and not escape_next:
                in_string = not in_string
                if in_string:
                    last_quote_pos = i
        
        # If we're in an unclosed string, find the last complete object before the string
        if in_string and last_quote_pos > 0:
            # Scan backwards from the unclosed string to find the last complete object
            # Look for the last complete key-value pair or object boundary
            before_string = truncated[:last_quote_pos]
            
            # Try to find the last complete object/array boundary before the string
            brace_depth = 0
            bracket_depth = 0
            in_string_check = False
            escape_next_check = False
            last_complete_pos = len(before_string)
            
            for i in range(len(before_string) - 1, -1, -1):
                char = before_string[i]
                
                if escape_next_check:
                    escape_next_check = False
                    continue
                
                if char == '\\':
                    escape_next_check = True
                    continue
                
                if char == '"' and not escape_next_check:
                    in_string_check = not in_string_check
                    continue
                
                if not in_string_check:
                    if char == '}':
                        brace_depth += 1
                    elif char == '{':
                        brace_depth -= 1
                        if brace_depth == 0 and bracket_depth == 0:
                            # Found a complete object boundary
                            last_complete_pos = i
                            break
                    elif char == ']':
                        bracket_depth += 1
                    elif char == '[':
                        bracket_depth -= 1
                        if bracket_depth == 0 and brace_depth == 0:
                            # Found a complete array boundary
                            last_complete_pos = i
                            break
                    elif char == ',' and brace_depth == 0 and bracket_depth == 0:
                        # Found a comma at root level - this might be a good truncation point
                        # But only if it's after a complete value
                        # Check if the previous character is } or ] or a quote
                        if i > 0 and before_string[i-1] in ['}', ']', '"']:
                            last_complete_pos = i
                            break
            
            if last_complete_pos < len(before_string):
                truncated = before_string[:last_complete_pos].rstrip().rstrip(',')
                self.logger.debug(f"🔧 Removed incomplete string content - truncated at position {last_complete_pos}")
        
        # Remove incomplete trailing content more aggressively
        # Pattern 1: Incomplete key-value pair at the end (e.g., "seal_fee_per)
        truncated = re.sub(r',\s*"[^"]*"\s*:\s*[^,}\]]*$', '', truncated)
        truncated = re.sub(r',\s*"[^"]*"\s*:\s*$', '', truncated)
        # Pattern 2: Incomplete key name (e.g., "seal_fee_per without closing quote)
        truncated = re.sub(r',\s*"[^"]*$', '', truncated)
        # Pattern 3: Incomplete string value
        truncated = re.sub(r':\s*"[^"]*$', ': null', truncated)
        truncated = truncated.rstrip().rstrip(',')
        
        # Find the last complete object/array boundary
        # Scan backwards to find where we can safely truncate
        last_complete_pos = len(truncated)
        brace_depth = 0
        bracket_depth = 0
        in_string = False
        escape_next = False
        
        for i in range(len(truncated) - 1, -1, -1):
            char = truncated[i]
            
            if escape_next:
                escape_next = False
                continue
            
            if char == '\\':
                escape_next = True
                continue
            
            if char == '"' and not escape_next:
                in_string = not in_string
                continue
            
            if not in_string:
                if char == '}':
                    brace_depth += 1
                elif char == '{':
                    brace_depth -= 1
                    if brace_depth == 0 and bracket_depth == 0:
                        # Found a complete object boundary
                        last_complete_pos = i
                        break
                elif char == ']':
                    bracket_depth += 1
                elif char == '[':
                    bracket_depth -= 1
                    if bracket_depth == 0 and brace_depth == 0:
                        # Found a complete array boundary
                        last_complete_pos = i
                        break
        
        # Truncate at the last complete position
        if last_complete_pos < len(truncated):
            truncated = truncated[:last_complete_pos + 1]
        
        # Count what needs to be closed
        open_braces = truncated.count('{') - truncated.count('}')
        open_brackets = truncated.count('[') - truncated.count(']')
        
        # Close structures (close arrays before objects)
        if open_brackets > 0:
            truncated += ']' * open_brackets
        if open_braces > 0:
            truncated += '}' * open_braces
        
        # Try to parse
        try:
            result = json.loads(truncated)
            self.logger.warning(f"⚠️ Successfully repaired truncated JSON - extracted partial data (truncated at position {error_pos})")
            return result
        except json.JSONDecodeError as parse_error:
            # Last resort: try to extract just the metadata and document_type if available
            metadata_match = re.search(r'"metadata"\s*:\s*\{[^}]*\}', truncated, re.DOTALL)
            doc_type_match = re.search(r'"document_type"\s*:\s*"[^"]*"', truncated)
            
            if metadata_match or doc_type_match:
                minimal_json = '{'
                if doc_type_match:
                    minimal_json += doc_type_match.group(0) + ','
                if metadata_match:
                    minimal_json += metadata_match.group(0) + ','
                # Try to extract rows array if it exists (even if incomplete)
                rows_match = re.search(r'"rows"\s*:\s*\[', truncated)
                if rows_match:
                    # Try to extract complete rows
                    rows_start = rows_match.end() - 1
                    rows_content = truncated[rows_start:]
                    # Count complete row objects
                    complete_rows = []
                    brace_depth = 0
                    bracket_depth = 1
                    in_string = False
                    escape_next = False
                    row_start = -1
                    
                    for i, char in enumerate(rows_content):
                        if escape_next:
                            escape_next = False
                            continue
                        if char == '\\':
                            escape_next = True
                            continue
                        if char == '"' and not escape_next:
                            in_string = not in_string
                            continue
                        if not in_string:
                            if char == '{':
                                if brace_depth == 0:
                                    row_start = i
                                brace_depth += 1
                            elif char == '}':
                                brace_depth -= 1
                                if brace_depth == 0 and bracket_depth == 1:
                                    complete_rows.append(rows_content[row_start:i+1])
                            elif char == '[':
                                bracket_depth += 1
                            elif char == ']':
                                bracket_depth -= 1
                                if bracket_depth == 0:
                                    break
                    
                    if complete_rows:
                        minimal_json += '"rows": [' + ','.join(complete_rows) + ']'
                    else:
                        minimal_json += '"rows": []'
                else:
                    minimal_json += '"rows": []'
                minimal_json = minimal_json.rstrip(',') + '}'
                try:
                    result = json.loads(minimal_json)
                    self.logger.warning("⚠️ Extracted metadata and partial rows - response was truncated")
                    return result
                except json.JSONDecodeError:
                    pass
            
            # If all else fails, raise the original error with helpful message
            model_name = os.getenv("DOCUMENT_EXTRACTION_MODEL", os.getenv("DEFAULT_MODEL", "gemini-2.5-pro"))
            error_msg = (
                f"Could not repair truncated JSON: {parse_error}. "
                f"The response appears to be truncated at position {error_pos}. "
                f"Current model: {model_name}. "
                f"SUGGESTION: Use a model with higher output limits (e.g., gemini-2.0-flash or gemini-2.5-pro) "
                f"by setting DEFAULT_MODEL environment variable. "
                f"Check available models at: https://ai.google.dev/gemini-api/docs/models"
            )
            raise ValueError(error_msg) from parse_error
    
    async def extract(
        self,
        document_file_bytes: bytes,
        document_filename: str,
        document_mime_type: str,
        instructions: Optional[str] = None,
        json_schema_file_bytes: Optional[bytes] = None,
        gemini_file_uri: Optional[str] = None,
        orchestration_config: Optional[Dict[str, Any]] = None
        ) -> Dict[str, Any]:
        """
        Extract structured data from document using provided schema and instructions.
        
        Args:
            document_file_bytes: Document file content as bytes (REQUIRED)
            document_filename: Original document filename
            document_mime_type: MIME type of the document
            instructions: Instructions text as string (OPTIONAL - uses default if None)
            json_schema_file_bytes: JSON schema file content as bytes (OPTIONAL - returns description if None)
            gemini_file_uri: Optional Gemini File API URI (for PDFs)
            
        Returns:
            Extraction result dictionary with structured data (if schema provided)
            OR document description/summary (if schema not provided)
            
        Raises:
            ValueError: For user input errors (4xx)
            RuntimeError: For system/LLM errors (5xx)
        """
        start_time = time.time()
        
        try:
            # Validate document file size
            if len(document_file_bytes) == 0:
                raise ValueError("Document file is empty (0 bytes)")
            
            if len(document_file_bytes) > self.MAX_DOCUMENT_SIZE:
                raise ValueError(
                    f"Document file too large: {len(document_file_bytes)} bytes. "
                    f"Maximum size is {self.MAX_DOCUMENT_SIZE} bytes "
                    f"({self.MAX_DOCUMENT_SIZE // 1024 // 1024} MB)"
                )
            
            # Load and validate schema and instructions (both optional)
            json_schema = None
            root_key = None
            
            if json_schema_file_bytes:
                json_schema = self._load_json_schema(json_schema_file_bytes)
                try:
                    # For array schemas, don't try to extract root key
                    if json_schema.get("type") == "array":
                        root_key = "data"  # Use default for arrays
                        self.logger.info("ℹ️ Array schema detected - using default root key 'data'")
                    else:
                        root_key = self._extract_document_root_key(json_schema)
                except ValueError as e:
                    # Root key extraction failed - use default
                    self.logger.warning(f"Root key extraction failed: {e}. Using default 'data'")
                    root_key = "data"
            else:
                self.logger.info("No JSON schema provided - will return document description/summary")
            
            instructions = self._load_instructions(instructions)
            if not instructions:
                self.logger.info("No instructions provided - using default instructions")
            
            self.logger.info(f"🔍 Extracting from document: {document_filename}")
            if json_schema:
                self.logger.info(f"📋 Using schema with root key: {root_key or 'data'}")
            else:
                self.logger.info("📋 No schema provided - will return document description/summary")
            
            # Prepare file info
            file_info = {
                "filename": document_filename,
                "mime_type": document_mime_type,
                "file_bytes": document_file_bytes,
                "gemini_file_uri": gemini_file_uri
            }
            
            # Route to format-specific handler
            try:
                self.logger.info(f"🔀 Routing to format-specific handler for MIME type: {document_mime_type}")
                
                if document_mime_type == 'application/pdf':
                    self.logger.info("📄 Using PDF Vision extraction")
                    extraction_result = await self._extract_with_vision(
                        file_info, json_schema, instructions, root_key
                    )
                elif document_mime_type in ['text/plain', 'text/csv', 'application/json', 'text/markdown', 'text/xml']:
                    self.logger.info(f"📝 Using text-based Vision extraction for {document_mime_type}")
                    extraction_result = await self._extract_with_vision(
                        file_info, json_schema, instructions, root_key
                    )
                elif document_mime_type.startswith('image/'):
                    self.logger.info(f"🖼️ Using image Vision extraction for {document_mime_type}")
                    # Validate image before processing
                    self._validate_image_file(
                        document_file_bytes,
                        document_mime_type,
                        document_filename
                    )
                    extraction_result = await self._extract_with_vision(
                        file_info, json_schema, instructions, root_key
                    )
                elif document_mime_type in ['application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                                          'application/msword']:
                    self.logger.info(f"📃 Using DOCX extraction for {document_mime_type}")
                    extraction_result = await self._extract_from_docx(
                        file_info, json_schema, instructions, root_key
                    )
                elif document_mime_type in ['application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                                          'application/vnd.ms-excel']:
                    self.logger.info(f"📊 Using Excel extraction for {document_mime_type}")
                    extraction_result = await self._extract_from_xlsx(
                        file_info, json_schema, instructions, root_key, orchestration_config
                    )
                elif document_mime_type == 'message/rfc822':
                    self.logger.info(f"📧 Using EML extraction for {document_mime_type}")
                    extraction_result = await self._extract_from_eml(
                        file_info, json_schema, instructions, root_key
                    )
                else:
                    # Default: Try Vision API
                    self.logger.warning(f"⚠️ Unknown MIME type {document_mime_type}, attempting Vision API")
                    extraction_result = await self._extract_with_vision(
                        file_info, json_schema, instructions, root_key
                    )
                
                # Log extraction result status
                if extraction_result is None:
                    self.logger.error(f"❌ Extraction method returned None for {document_mime_type}")
                else:
                    self.logger.info(f"✅ Extraction completed, result type: {type(extraction_result).__name__}")
                    
            except ValueError as e:
                # File format errors - user error (4xx)
                error_msg = str(e).lower()
                if "unsupported" in error_msg or "corrupted" in error_msg or "invalid" in error_msg:
                    raise ValueError(
                        f"Unsupported or invalid document format: {e}"
                    ) from e
                raise
            except Exception as e:
                self.logger.error(f"❌ Extraction handler failed: {type(e).__name__}: {e}", exc_info=True)
                raise
            
            execution_time_ms = int((time.time() - start_time) * 1000)

            # Validate extraction result is not None
            if extraction_result is None:
                self.logger.error("❌ Extraction returned None - this indicates a critical failure in the extraction process")
                raise RuntimeError(
                    "Document extraction failed: Extraction process returned no data. "
                    "This may be due to an unsupported document format, corrupted file, or LLM service error. "
                    "Check server logs for detailed error information."
                )

            # Handle array schema differently - return data directly instead of wrapped format
            is_array_schema = json_schema and json_schema.get("type") == "array"

            if is_array_schema and isinstance(extraction_result, dict) and "data" in extraction_result:
                # For array schemas, return the data array directly
                self.logger.info(f"✅ Array schema detected - returning data array directly ({len(extraction_result.get('data', []))} objects)")

                # Add execution metadata to the array schema result
                if "extraction_metadata" not in extraction_result or extraction_result.get("extraction_metadata") is None:
                    extraction_result["extraction_metadata"] = {}
                extraction_result["extraction_metadata"]["execution_time_ms"] = execution_time_ms

                return extraction_result
            else:
                # Standard object schema - validate and return wrapped format
                if not isinstance(extraction_result, dict):
                    raise RuntimeError(
                        f"Extraction returned invalid type: {type(extraction_result).__name__}. "
                        "Expected a dictionary."
                    )

                # Add execution metadata
                extraction_result["extraction_metadata"]["execution_time_ms"] = execution_time_ms

            self.logger.info(
                f"✅ Extraction complete in {execution_time_ms}ms"
            )

            return extraction_result
            
        except ValueError:
            # Re-raise user errors as-is
            raise
        except Exception as e:
            self.logger.error(f"❌ Document extraction failed: {e}", exc_info=True)
            execution_time_ms = int((time.time() - start_time) * 1000)
            
            # Preserve original error type and message for better error handling
            error_type = type(e).__name__
            error_msg = str(e)
            
            # Log detailed error information
            self.logger.error(f"Error type: {error_type}")
            self.logger.error(f"Error message: {error_msg}")
            
            # If it's already a RuntimeError or ValueError, re-raise as-is
            if isinstance(e, (RuntimeError, ValueError)):
                raise
            
            # Wrap unexpected errors as RuntimeError (system error) but preserve original error info
            raise RuntimeError(
                f"Document extraction failed: {error_type}: {error_msg}"
            ) from e

    async def extract_from_text(
        self,
        text_content: str,
        instructions: Optional[str] = None,
        json_schema_file_bytes: Optional[bytes] = None,
        content_source: str = "text"
        ) -> Dict[str, Any]:
        """
        Extract structured data from raw text content using provided schema and instructions.

        This method is useful for extracting data from:
        - Email threads (formatted as text)
        - Pre-extracted text content
        - Any text-based content that doesn't require document parsing

        Args:
            text_content: Raw text content to extract from (REQUIRED)
            instructions: Instructions text as string (OPTIONAL - uses default if None)
            json_schema_file_bytes: JSON schema file content as bytes (OPTIONAL - returns description if None)
            content_source: Description of the content source for logging (default: "text")

        Returns:
            Extraction result dictionary with structured data (if schema provided)
            OR content description/summary (if schema not provided)

        Raises:
            ValueError: For user input errors (4xx)
            RuntimeError: For system/LLM errors (5xx)
        """
        start_time = time.time()

        try:
            # Validate text content
            if not text_content or not text_content.strip():
                raise ValueError("Text content is empty")

            text_content = text_content.strip()

            # Check text content size
            if len(text_content) > self.MAX_EXTRACTED_TEXT_LENGTH:
                raise ValueError(
                    f"Text content too large: {len(text_content)} characters. "
                    f"Maximum size is {self.MAX_EXTRACTED_TEXT_LENGTH} characters "
                    f"({self.MAX_EXTRACTED_TEXT_LENGTH // 1000}k chars)"
                )

            # Load and validate schema and instructions (both optional)
            json_schema = None
            root_key = None

            if json_schema_file_bytes:
                json_schema = self._load_json_schema(json_schema_file_bytes)
                try:
                    # For array schemas, don't try to extract root key
                    if json_schema.get("type") == "array":
                        root_key = "data"  # Use default for arrays
                        self.logger.info("ℹ️ Array schema detected - using default root key 'data'")
                    else:
                        root_key = self._extract_document_root_key(json_schema)
                except ValueError as e:
                    # Root key extraction failed - use default
                    self.logger.warning(f"Root key extraction failed: {e}. Using default 'data'")
                    root_key = "data"
            else:
                self.logger.info("No JSON schema provided - will return content description/summary")

            instructions = self._load_instructions(instructions)
            if not instructions:
                self.logger.info("No instructions provided - using default instructions")

            self.logger.info(f"🔍 Extracting from {content_source} content ({len(text_content)} characters)")
            if json_schema:
                self.logger.info(f"📋 Using schema with root key: {root_key or 'data'}")
            else:
                self.logger.info("📋 No schema provided - will return content description/summary")

            # Use the internal text extraction method
            try:
                extraction_result = await self._extract_from_text_content(
                    text_content=text_content,
                    json_schema=json_schema,
                    instructions=instructions,
                    root_key=root_key,
                    filename=content_source
                )
            except ValueError as e:
                # User input errors - re-raise
                raise
            except Exception as e:
                self.logger.error(f"❌ Text extraction failed: {type(e).__name__}: {e}", exc_info=True)
                raise

            execution_time_ms = int((time.time() - start_time) * 1000)

            # Validate extraction result is not None
            if extraction_result is None:
                self.logger.error("❌ Extraction returned None - this indicates a critical failure in the extraction process")
                raise RuntimeError(
                    "Text extraction failed: Extraction process returned no data. "
                    "This may be due to LLM service error or content issues. "
                    "Check server logs for detailed error information."
                )

            # Handle array schema differently - return data directly instead of wrapped format
            is_array_schema = json_schema and json_schema.get("type") == "array"

            if is_array_schema and isinstance(extraction_result, dict) and "data" in extraction_result:
                # For array schemas, return the data array directly
                self.logger.info(f"✅ Array schema detected - returning data array directly ({len(extraction_result.get('data', []))} objects)")

                # Add execution metadata to the array schema result
                if "extraction_metadata" not in extraction_result or extraction_result.get("extraction_metadata") is None:
                    extraction_result["extraction_metadata"] = {}
                extraction_result["extraction_metadata"]["execution_time_ms"] = execution_time_ms
                extraction_result["extraction_metadata"]["content_source"] = content_source

                return extraction_result
            else:
                # Standard object schema - validate and return wrapped format
                if not isinstance(extraction_result, dict):
                    raise RuntimeError(
                        f"Extraction returned invalid type: {type(extraction_result).__name__}. "
                        "Expected a dictionary."
                    )

                # Add execution metadata
                if "extraction_metadata" not in extraction_result or extraction_result.get("extraction_metadata") is None:
                    extraction_result["extraction_metadata"] = {}
                extraction_result["extraction_metadata"]["execution_time_ms"] = execution_time_ms
                extraction_result["extraction_metadata"]["content_source"] = content_source

            self.logger.info(
                f"✅ Text extraction complete in {execution_time_ms}ms"
            )

            return extraction_result

        except ValueError:
            # Re-raise user errors as-is
            raise
        except Exception as e:
            self.logger.error(f"❌ Text extraction failed: {e}", exc_info=True)
            execution_time_ms = int((time.time() - start_time) * 1000)

            # Preserve original error type and message for better error handling
            error_type = type(e).__name__
            error_msg = str(e)

            # Log detailed error information
            self.logger.error(f"Error type: {error_type}")
            self.logger.error(f"Error message: {error_msg}")

            # If it's already a RuntimeError or ValueError, re-raise as-is
            if isinstance(e, (RuntimeError, ValueError)):
                raise

            # Wrap unexpected errors as RuntimeError (system error) but preserve original error info
            raise RuntimeError(
                f"Text extraction failed: {error_type}: {error_msg}"
            ) from e

