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

## CLI Usage

Run with defaults (`data/raw`, `data/processed`, `data/manifests/documents.csv`):

```bash
lankadocs-ingest
```

Or use a configuration file and overrides:

```bash
lankadocs-ingest --config configs/ingestion.toml --no-ocr --json
```

Module invocation without installing console scripts:

```bash
PYTHONPATH=src python -m lankadocs --config configs/ingestion.toml
```

Available flags:

- `--config PATH`: Load defaults from a TOML file (`configs/ingestion.toml`)
- `--input-dir PATH`: Raw PDF directory
- `--output-dir PATH`: Output directory for `pages.jsonl` and `chunks.jsonl`
- `--manifest PATH`: CSV manifest path
- `--ocr` / `--no-ocr`: Enable or disable OCR fallback
- `--languages STR`: Tesseract language string (default `sin+tam+eng`)
- `--dpi INT`: OCR rasterization DPI (default `300`)
- `--minimum-native INT`: Minimum visible characters for native extraction (default `40`)
- `--chunk-target INT`: Target chunk character length (default `2200`)
- `--chunk-overlap INT`: Chunk overlap in characters (default `300`)
- `--chunk-minimum INT`: Minimum chunk character length (default `80`)
- `--json`: Print a JSON summary to stdout

## Output Schemas

Outputs are written atomically as UTF-8 JSON Lines:

- `pages.jsonl`: `document_id`, `page_number`, `text`, `extraction_method` (`native` | `ocr`), `language` (`si` | `ta` | `en` | `mixed` | `und`), `source_file`, `native_character_count`, `ocr_confidence`, `warnings`
- `chunks.jsonl`: `chunk_id`, `document_id`, `page_number`, `text`, `language`, `extraction_method`, `source_file`, `start_character`, `end_character`

## Running Tests

```bash
pytest
```
