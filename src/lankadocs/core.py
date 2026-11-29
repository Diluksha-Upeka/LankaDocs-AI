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

@dataclass(slots=True)
class ScoredChunk:
    chunk: ChunkRecord
    score: float
    rank: int
    method: str
    component_scores: dict[str, float] = field(default_factory=dict)
    component_ranks: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            'chunk': self.chunk.to_dict(),
            'score': self.score,
            'rank': self.rank,
            'method': self.method,
            'component_scores': dict(self.component_scores),
            'component_ranks': dict(self.component_ranks),
        }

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

def looks_usable(text: str, minimum_characters: int = 40) -> bool:
    visible = [char for char in text if not char.isspace()]
    if len(visible) < minimum_characters or not any(char.isalnum() for char in visible):
        return False
    meaningful = sum(
        char.isalnum()
        or unicodedata.category(char).startswith('M')
        or char in '.,:;!?()[]-/\'"\u200c\u200d'
        for char in visible
    )
    return meaningful / len(visible) >= 0.55

def _is_cluster_continuation(char: str) -> bool:
    return unicodedata.category(char).startswith('M') or char in ('\u200c', '\u200d')

def chunk_page(page: PageRecord, target: int = 2200, overlap: int = 300,
               minimum: int = 80) -> list[ChunkRecord]:
    if overlap < 0 or minimum < 0:
        raise ValueError('overlap and minimum must be non-negative')
    if target <= overlap:
        raise ValueError('target must exceed overlap')
    text = page.text.strip()
    if not text:
        return []
    chunks: list[ChunkRecord] = []
    start = 0
    previous_end = 0
    while start < len(text):
        end = min(start + target, len(text))
        if end < len(text):
            boundary = max(
                text.rfind('\n\n', start, end),
                text.rfind('\n', start, end),
                text.rfind('. ', start, end),
                text.rfind(' ', start, end),
            )
            if boundary >= start + minimum:
                end = boundary + 1
            else:
                while end > start + 1 and _is_cluster_continuation(text[end]):
                    end -= 1
        value = text[start:end].strip()
        uncovered_tail = end == len(text) and end > previous_end and start >= previous_end
        if value and (len(value) >= minimum or not chunks or uncovered_tail):
            identity = f'{page.document_id}:{page.page_number}:{start}:{end}'
            chunks.append(ChunkRecord(
                hashlib.sha1(identity.encode()).hexdigest()[:16], page.document_id,
                page.page_number, value, page.language, page.extraction_method,
                page.source_file, start, end))
            previous_end = end
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        while next_start < end and _is_cluster_continuation(text[next_start]):
            next_start += 1
        if next_start < end and not text[next_start - 1].isspace():
            word_break = text.find(' ', next_start, end)
            if (
                word_break != -1
                and (word_break - next_start) <= max(overlap // 2, 40)
                and (end - (word_break + 1)) >= minimum
            ):
                next_start = word_break + 1
        start = next_start
    return chunks
