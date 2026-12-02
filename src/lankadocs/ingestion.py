from __future__ import annotations

import csv
import hashlib
from pathlib import Path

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
        if name in result or document_id in ids:
            raise ValueError(f'Duplicate manifest identity on row {number}')
        result[name] = row
        ids.add(document_id)
    return result
