# LankaDocs AI

Multilingual Sri Lankan document intelligence pipeline supporting Sinhala (`si`), Tamil (`ta`), and English (`en`) PDFs:

- **Milestone 1**: Manifest validation, PyMuPDF native text extraction, Tesseract OCR fallback, Unicode-safe normalization/language detection, and page-aware chunking.
- **Milestone 2**: Multilingual BM25 sparse indexing, configurable dense embedding indexes (`all-MiniLM-L6-v2`, `intfloat/multilingual-e5-base`, `BAAI/bge-m3`, `paraphrase-multilingual-MiniLM-L12-v2`) with local NumPy or Qdrant storage, Reciprocal Rank Fusion (RRF) hybrid retrieval, cross-encoder/lexical reranking, and evidence confidence assessment.

## Project Structure

```text
lankadocs-ai/
├── configs/
│   ├── ingestion.toml          # Default ingestion paths, OCR, and chunking settings
│   ├── models.yaml             # Embedding & reranker model definitions
│   └── retrieval.yaml          # Hybrid RRF, reranking, and confidence thresholds
├── data/
│   ├── manifests/
│   │   └── documents.csv       # Document registry & SHA-256 checksums
│   ├── processed/              # Generated pages.jsonl and chunks.jsonl
│   ├── indexes/                # Generated BM25 and dense/Qdrant indexes (gitignored)
│   └── raw/                    # Input PDF files (gitignored except .gitkeep)
├── scripts/
│   └── build_index.py          # Build BM25 and dense indexes from chunks.jsonl
├── src/lankadocs/
│   ├── __init__.py
│   ├── __main__.py
│   ├── api/
│   │   ├── app.py              # FastAPI backend (/health, /configs, /search, page preview)
│   │   └── service.py          # Citation enrichment & PDF page rendering
│   ├── cli.py                  # lankadocs-ingest CLI entrypoint
│   ├── cli_retrieval.py        # lankadocs-index and lankadocs-search CLI entrypoints
│   ├── core.py                 # Normalization, language detection, usability, chunking
│   ├── ingestion.py            # Manifest loading, PyMuPDF extraction, OCR fallback, JSONL output
│   ├── indexing/
│   │   ├── sparse.py           # Unicode-safe tokenization and BM25Okapi index
│   │   └── dense.py            # SentenceTransformers + local/Qdrant dense vector index
│   └── retrieval/
│       ├── hybrid.py           # RRF fusion and HybridRetriever
│       ├── reranker.py         # CrossEncoder and lexical overlap rerankers
│       └── confidence.py       # Explicit evidence sufficiency policy
├── app/
│   └── streamlit_app.py        # Streamlit research prototype UI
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

## Indexing & Retrieval (Milestone 2)

Embedding models and prefixes are configured in `configs/models.yaml` (including `query: ` and `passage: ` prefixes for `intfloat/multilingual-e5-base`), and hybrid fusion / confidence thresholds live in `configs/retrieval.yaml`.

Build BM25 and dense indexes from `data/processed/chunks.jsonl`:

```bash
lankadocs-index --model e5-base --backend local --json
# or via script:
python scripts/build_index.py --model bge-m3 --backend qdrant
```

Query with BM25, dense, or hybrid RRF retrieval (optionally with reranking):

```bash
lankadocs-search "university admissions circular" --mode hybrid --model e5-base --rerank cross-encoder --json
```

## API & Prototype UI

Launch the Streamlit research UI (works directly against local indexes, or via the FastAPI URL):

```bash
streamlit run app/streamlit_app.py
```

Or start the FastAPI service (`GET /health`, `GET /configs`, `POST /search`, `GET /documents/{document_id}/pages/{page_number}/preview`):

```bash
lankadocs-api
# or:
PYTHONPATH=src uvicorn lankadocs.api.app:app --reload
```

## Running Tests

```bash
pytest
```
