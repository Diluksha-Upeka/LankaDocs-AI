from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any

SPACE_RE = re.compile(r'[ \t\f\v]+')
BLANK_RE = re.compile(r'\n{3,}')
RANGES = {
    'si': ((0x0D80, 0x0DFF),),
    'ta': ((0x0B80, 0x0BFF),),
    'en': ((0x0041, 0x005A), (0x0061, 0x007A)),
}

@dataclass(slots=True)
class PageRecord:
    document_id: str
    page_number: int
    text: str
    extraction_method: str
    language: str
    source_file: str
    native_character_count: int = 0
    ocr_confidence: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    page_number: int
    text: str
    language: str
    extraction_method: str
    source_file: str
    start_character: int
    end_character: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def normalize_text(text: str) -> str:
    '''Normalize layout while preserving Sinhala and Tamil Unicode marks.'''
    text = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n'))
    lines = [SPACE_RE.sub(' ', line).strip() for line in text.splitlines()]
    return BLANK_RE.sub('\n\n', '\n'.join(lines)).strip()

def detect_language(text: str) -> str:
    counts = {language: 0 for language in RANGES}
    for char in text:
        point = ord(char)
        for language, ranges in RANGES.items():
            if any(start <= point <= end for start, end in ranges):
                counts[language] += 1
                break
    present = [key for key, count in counts.items() if count]
    if not present:
        return 'und'
    ordered = sorted(counts, key=lambda key: counts[key], reverse=True)
    total = sum(counts.values())
    if len(present) > 1 and counts[ordered[1]] / total >= 0.20:
        return 'mixed'
    return ordered[0]

