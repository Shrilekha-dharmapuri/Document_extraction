# Document Extraction

A project for extracting structured information from documents such as PDFs, images, scanned forms, and text files.

## Features

- Extract text from documents
- Parse key fields (for example: name, date, invoice number, totals)
- Support scanned files with OCR-ready workflow
- Export extracted data to JSON/CSV
- Easy to extend with custom extraction rules

## Project Structure

```text
Document_extraction/
├── data/             # Input documents
├── output/           # Extracted results
├── src/              # Extraction scripts/modules
├── tests/            # Test files
└── readme.md
```

## Requirements

- Python 3.9+ (recommended)
- pip
- (Optional) OCR tools like Tesseract for scanned documents

## Setup

1. Clone or open this project.
2. Create and activate a virtual environment.
3. Install dependencies.

Example:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the extraction pipeline on a document:

```bash
python src/main.py --input data/sample.pdf --output output/result.json
```

Example with a directory:

```bash
python src/main.py --input data/ --output output/
```

## Configuration

You can configure extraction behavior (field mapping, regex patterns, OCR options) in a config file such as:

```text
config.yaml
```

Recommended config sections:

- Input formats
- OCR enable/disable
- Field extraction rules
- Output format (JSON/CSV)

## Output

Typical extracted output:

```json
{
  "file_name": "sample.pdf",
  "fields": {
    "document_type": "invoice",
    "invoice_number": "INV-1024",
    "date": "2026-04-08",
    "total_amount": "1250.00"
  }
}
```

## Development Notes

- Keep extraction logic modular in `src/`.
- Add tests whenever you add new document patterns.
- Store sample documents in `data/` for repeatable testing.

## Roadmap

- Add better table extraction
- Improve OCR confidence handling
- Add batch processing report
- Add API endpoint for upload-and-extract

## Contributing

1. Create a feature branch.
2. Make your changes.
3. Add or update tests.
4. Open a pull request.

## License

Add your project license here (for example: MIT).
