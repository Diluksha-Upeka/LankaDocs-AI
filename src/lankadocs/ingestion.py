from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

from .core import ChunkRecord, PageRecord, chunk_page, detect_language, looks_usable, normalize_text

REQUIRED = {'document_id', 'file_name', 'title', 'publisher', 'languages', 'source_url', 'license'}

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def load_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f'Document manifest not found: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        missing = sorted(REQUIRED - set(reader.fieldnames or []))
        if missing:
            raise ValueError('Manifest is missing columns: ' + ', '.join(missing))
        rows = list(reader)
    result = {}
    ids = set()
    for number, row in enumerate(rows, 2):
        name = (row.get('file_name') or '').strip()
        document_id = (row.get('document_id') or '').strip()
        if not name or not document_id:
            raise ValueError(f'Manifest row {number} requires document_id and file_name')
        if '/' in name or '\\' in name or Path(name).name != name:
            raise ValueError(f'Manifest row {number} file_name must be a filename without directories: {name}')
        sha = (row.get('sha256') or '').strip().lower()
        if sha and (len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)):
            raise ValueError(f'Manifest row {number} has invalid sha256 digest')
        if name in result or document_id in ids:
            raise ValueError(f'Duplicate manifest identity on row {number}')
        result[name] = row
        ids.add(document_id)
    return result

def ocr_page(page: object, languages: str, dpi: int) -> tuple[str, float | None]:
    import fitz
    from PIL import Image
    try:
        import pytesseract
        from pytesseract import Output
    except ImportError as exc:
        raise RuntimeError('Install pytesseract and Tesseract to run OCR') from exc
    command = os.getenv('TESSERACT_CMD')
    if command:
        pytesseract.pytesseract.tesseract_cmd = command
    pixmap = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
    image = Image.frombytes('RGB', (pixmap.width, pixmap.height), pixmap.samples)
    try:
        data = pytesseract.image_to_data(image, lang=languages, output_type=Output.DICT)
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError('Install Tesseract or set TESSERACT_CMD') from exc
    except pytesseract.TesseractError as exc:
        raise RuntimeError(f'Install OCR language packs for {languages}') from exc
    words = []
    confidence = []
    for word, raw in zip(data.get('text', []), data.get('conf', []), strict=False):
        if word.strip():
            words.append(word.strip())
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            confidence.append(value)
    mean = sum(confidence) / len(confidence) if confidence else None
    return ' '.join(words), mean

def extract_pdf(path: Path, document_id: str, ocr_enabled: bool = True,
                languages: str = 'sin+tam+eng', dpi: int = 300,
                minimum_native: int = 40) -> list[PageRecord]:
    import fitz
    records = []
    with fitz.open(path) as document:
        if document.needs_pass:
            raise ValueError(f'Password-protected PDF is not supported: {path.name}')
        for index, page in enumerate(document):
            native = normalize_text(page.get_text('text'))
            text, method, score = native, 'native', None
            warnings = []
            if not looks_usable(native, minimum_native):
                if ocr_enabled:
                    raw, score = ocr_page(page, languages, dpi)
                    text = normalize_text(raw)
                    method = 'ocr'
                    if not text:
                        warnings.append('OCR returned no text')
                else:
                    warnings.append('Native text insufficient; OCR disabled')
            records.append(PageRecord(document_id, index + 1, text, method,
                                      detect_language(text), path.name, len(native), score, warnings))
    return records

def write_jsonl(path: Path, records: Iterable[PageRecord | ChunkRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + '\n')
    temporary.replace(path)

def ingest(input_dir: Path, output_dir: Path, manifest_path: Path, ocr_enabled: bool = True,
           languages: str = 'sin+tam+eng', dpi: int = 300, minimum_native: int = 40,
           target: int = 2200, overlap: int = 300, minimum: int = 80):
    manifest = load_manifest(manifest_path)
    input_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(
        (item for item in input_dir.iterdir() if item.is_file() and item.suffix.lower() == '.pdf'),
        key=lambda item: item.name,
    )
    unknown = [item.name for item in pdfs if item.name not in manifest]
    missing = [name for name in manifest if not (input_dir / name).is_file()]
    if unknown:
        raise ValueError('Register PDFs in manifest: ' + ', '.join(unknown))
    if missing:
        raise ValueError('Manifest references missing PDFs: ' + ', '.join(missing))
    pages = []
    for path in pdfs:
        row = manifest[path.name]
        expected = (row.get('sha256') or '').strip().lower()
        if expected and expected != file_sha256(path):
            raise ValueError(f'SHA-256 mismatch for {path.name}')
        pages.extend(extract_pdf(path, row['document_id'], ocr_enabled, languages, dpi, minimum_native))
    chunks = [chunk for page in pages for chunk in chunk_page(page, target, overlap, minimum)]
    write_jsonl(output_dir / 'pages.jsonl', pages)
    write_jsonl(output_dir / 'chunks.jsonl', chunks)
    return pages, chunks
