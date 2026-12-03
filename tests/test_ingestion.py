from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import fitz
import pytest

from lankadocs.ingestion import extract_pdf, file_sha256, ingest, load_manifest


def _write_manifest(path: Path, rows: list[dict[str, str]], fieldnames: list[str] | None = None) -> None:
    fields = fieldnames or [
        'document_id',
        'file_name',
        'title',
        'publisher',
        'publication_date',
        'languages',
        'source_url',
        'license',
        'downloaded_at',
        'sha256',
        'notes',
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _make_pdf(path: Path, pages: list[str], password: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(72, 72, 520, 720), text, fontsize=11)
    if password:
        doc.save(
            path,
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw=password,
            user_pw=password,
        )
    else:
        doc.save(path)
    doc.close()


def _install_fake_pytesseract(
    monkeypatch: pytest.MonkeyPatch,
    *,
    words: list[str] | None = None,
    confs: list[str] | None = None,
    error: Exception | None = None,
) -> dict[str, object]:
    recorded: dict[str, object] = {}

    class TesseractNotFoundError(Exception):
        pass

    class TesseractError(Exception):
        pass

    class Output:
        DICT = 'dict'

    class Inner:
        tesseract_cmd = 'tesseract'

    inner = Inner()

    def image_to_data(image: object, lang: str, output_type: str) -> dict[str, list[str]]:
        recorded['lang'] = lang
        recorded['output_type'] = output_type
        recorded['tesseract_cmd'] = inner.tesseract_cmd
        recorded['image_size'] = getattr(image, 'size', None)
        if error is not None:
            if isinstance(error, FileNotFoundError):
                raise TesseractNotFoundError('missing binary')
            raise TesseractError('missing lang')
        return {
            'text': words if words is not None else ['Gazette', 'Notice', '2026'],
            'conf': confs if confs is not None else ['92', '88', '-1'],
        }

    fake = types.ModuleType('pytesseract')
    fake.TesseractNotFoundError = TesseractNotFoundError
    fake.TesseractError = TesseractError
    fake.Output = Output
    fake.pytesseract = inner
    fake.image_to_data = image_to_data
    monkeypatch.setitem(sys.modules, 'pytesseract', fake)
    return recorded


def test_load_manifest_validates_structure_and_identities(tmp_path: Path) -> None:
    manifest_path = tmp_path / 'documents.csv'
    with pytest.raises(FileNotFoundError):
        load_manifest(manifest_path)

    _write_manifest(manifest_path, [], fieldnames=['document_id', 'file_name'])
    with pytest.raises(ValueError, match='missing columns'):
        load_manifest(manifest_path)

    base_row = {
        'document_id': 'doc-1',
        'file_name': 'doc1.pdf',
        'title': 'Sample Act',
        'publisher': 'Government Press',
        'languages': 'en',
        'source_url': 'https://example.org/doc1.pdf',
        'license': 'public-domain',
    }
    _write_manifest(manifest_path, [base_row])
    loaded = load_manifest(manifest_path)
    assert 'doc1.pdf' in loaded
    assert loaded['doc1.pdf']['document_id'] == 'doc-1'

    _write_manifest(manifest_path, [{**base_row, 'file_name': '../escape.pdf'}])
    with pytest.raises(ValueError, match='without directories'):
        load_manifest(manifest_path)

    _write_manifest(manifest_path, [{**base_row, 'sha256': 'not-a-hash'}])
    with pytest.raises(ValueError, match='invalid sha256'):
        load_manifest(manifest_path)

    _write_manifest(manifest_path, [base_row, {**base_row, 'file_name': 'doc2.pdf'}])
    with pytest.raises(ValueError, match='Duplicate manifest identity'):
        load_manifest(manifest_path)


def test_extract_pdf_native_and_encrypted(tmp_path: Path) -> None:
    native_pdf = tmp_path / 'native.pdf'
    page1 = 'Government Gazette Notification on Provincial Land Administration and Registration Rules. ' * 2
    page2 = 'Second page of official circular with sufficient English text for native extraction.'
    _make_pdf(native_pdf, [page1, page2])

    pages = extract_pdf(native_pdf, 'doc-native', ocr_enabled=False)
    assert len(pages) == 2
    assert all(p.extraction_method == 'native' for p in pages)
    assert pages[0].language == 'en'
    assert pages[0].warnings == []

    locked_pdf = tmp_path / 'locked.pdf'
    _make_pdf(locked_pdf, ['Secret'], password='pass')
    with pytest.raises(ValueError, match='Password-protected'):
        extract_pdf(locked_pdf, 'doc-locked')


def test_extract_pdf_ocr_fallback_and_warnings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blank_pdf = tmp_path / 'scanned.pdf'
    _make_pdf(blank_pdf, [''])

    disabled = extract_pdf(blank_pdf, 'doc-scan', ocr_enabled=False)
    assert disabled[0].extraction_method == 'native'
    assert 'Native text insufficient; OCR disabled' in disabled[0].warnings

    monkeypatch.setenv('TESSERACT_CMD', '/custom/tesseract')
    recorded = _install_fake_pytesseract(monkeypatch)
    ocr_pages = extract_pdf(blank_pdf, 'doc-scan', ocr_enabled=True, languages='sin+eng', dpi=150)
    assert ocr_pages[0].extraction_method == 'ocr'
    assert ocr_pages[0].text == 'Gazette Notice 2026'
    assert ocr_pages[0].ocr_confidence == pytest.approx(90.0)
    assert recorded['lang'] == 'sin+eng'
    assert recorded['tesseract_cmd'] == '/custom/tesseract'

    _install_fake_pytesseract(monkeypatch, words=[' ', ''], confs=['-1'])
    empty_ocr = extract_pdf(blank_pdf, 'doc-scan', ocr_enabled=True)
    assert 'OCR returned no text' in empty_ocr[0].warnings

    _install_fake_pytesseract(monkeypatch, error=FileNotFoundError())
    with pytest.raises(RuntimeError, match='Install Tesseract'):
        extract_pdf(blank_pdf, 'doc-scan', ocr_enabled=True)

    _install_fake_pytesseract(monkeypatch, error=RuntimeError())
    with pytest.raises(RuntimeError, match='Install OCR language packs'):
        extract_pdf(blank_pdf, 'doc-scan', ocr_enabled=True)


def test_ingest_end_to_end_and_checksum_checks(tmp_path: Path) -> None:
    raw_dir = tmp_path / 'raw'
    out_dir = tmp_path / 'processed'
    manifest_path = tmp_path / 'documents.csv'

    pdf_path = raw_dir / 'circular.pdf'
    _make_pdf(
        pdf_path,
        ['Official circular issued by the Ministry of Public Administration in Colombo Sri Lanka. ' * 3],
    )
    digest = file_sha256(pdf_path)

    row = {
        'document_id': 'circ-2026-01',
        'file_name': 'circular.pdf',
        'title': 'Public Administration Circular',
        'publisher': 'Ministry',
        'languages': 'en',
        'source_url': 'https://example.org/circular.pdf',
        'license': 'public-domain',
        'sha256': digest,
    }
    _write_manifest(manifest_path, [row])

    pages, chunks = ingest(raw_dir, out_dir, manifest_path, ocr_enabled=False, target=120, overlap=20, minimum=20)
    assert len(pages) == 1
    assert len(chunks) >= 2

    pages_lines = (out_dir / 'pages.jsonl').read_text(encoding='utf-8').splitlines()
    chunks_lines = (out_dir / 'chunks.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(pages_lines) == 1
    assert len(chunks_lines) == len(chunks)
    assert json.loads(pages_lines[0])['document_id'] == 'circ-2026-01'
    assert json.loads(chunks_lines[0])['source_file'] == 'circular.pdf'

    _write_manifest(manifest_path, [{**row, 'sha256': '0' * 64}])
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        ingest(raw_dir, out_dir, manifest_path, ocr_enabled=False)

    _write_manifest(manifest_path, [])
    with pytest.raises(ValueError, match='Register PDFs in manifest'):
        ingest(raw_dir, out_dir, manifest_path, ocr_enabled=False)

    pdf_path.unlink()
    _write_manifest(manifest_path, [{**row, 'file_name': 'missing.pdf'}])
    with pytest.raises(ValueError, match='Manifest references missing PDFs'):
        ingest(raw_dir, out_dir, manifest_path, ocr_enabled=False)
