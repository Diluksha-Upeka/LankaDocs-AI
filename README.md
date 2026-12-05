# LankaDocs AI

Multilingual Sri Lankan document ingestion pipeline (Milestone 1) supporting Sinhala (`si`), Tamil (`ta`), and English (`en`) PDFs with manifest validation, native text extraction, Tesseract OCR fallback, Unicode-safe normalization/language detection, and page-aware chunking.

## Project Structure

```text
lankadocs-ai/
├── configs/
│   └── ingestion.toml          # Default ingestion paths, OCR, and chunking settings
├── data/
│   ├── manifests/
│   │   └── documents.csv       # Document registry & SHA-256 checksums
│   ├── processed/              # Generated pages.jsonl and chunks.jsonl
│   └── raw/                    # Input PDF files (gitignored except .gitkeep)
├── src/lankadocs/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                  # lankadocs-ingest CLI entrypoint
│   ├── core.py                 # Normalization, language detection, usability, chunking
│   └── ingestion.py            # Manifest loading, PyMuPDF extraction, OCR fallback, JSONL output
├── tests/                      # Pytest suite
└── pyproject.toml
```

## Setup

Requires Python `>=3.11`.

```bash
pip install -e ".[dev]"
```

### OCR Prerequisites (Optional for Scanned PDFs)

When native PDF text is absent or fails usability checks, the pipeline falls back to Tesseract OCR via `pytesseract`:

- Install Tesseract OCR and language packs for Sinhala (`sin`), Tamil (`tam`), and English (`eng`).
- If `tesseract` is not on your `PATH`, set `TESSERACT_CMD` to the executable path.
- Pass `--no-ocr` to skip OCR fallback and emit warnings instead.

## Document Manifest (`data/manifests/documents.csv`)

Every PDF in the input directory must be registered in the manifest, and every manifest row must correspond to a PDF in the input directory.

Required columns:

- `document_id` (unique non-empty identifier)
- `file_name` (unique PDF filename inside `input_dir`, no directory separators)
- `title`
- `publisher`
- `languages`
- `source_url`
- `license`

Optional columns:

- `publication_date`, `downloaded_at`, `notes`
- `sha256` (if provided, validated as 64-character hex and checked against the PDF file)

