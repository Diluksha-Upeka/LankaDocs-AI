from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Sequence

from rank_bm25 import BM25Okapi

from ..core import ChunkRecord, ScoredChunk

# Preserve Sinhala (U+0D80-0DFF), Tamil (U+0B80-0BFF), and ZWJ/ZWNJ inside tokens.
TOKEN_RE = re.compile(r'[\w\u0B80-\u0BFF\u0D80-\u0DFF\u200c\u200d]+', re.UNICODE)


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize Sinhala, Tamil, and English text without splitting combining marks."""
    normalized = unicodedata.normalize('NFC', text).lower()
    return TOKEN_RE.findall(normalized)


def load_chunks(path: Path) -> list[ChunkRecord]:
    """Load ChunkRecord entries from a UTF-8 JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f'Chunks file not found: {path}')
    chunks: list[ChunkRecord] = []
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid JSON on line {line_number} of {path}') from exc
            chunks.append(ChunkRecord(**payload))
    return chunks


def save_chunks(path: Path, chunks: Sequence[ChunkRecord]) -> None:
    """Persist ChunkRecord entries atomically as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + '\n')
    temporary.replace(path)


class BM25Index:
    """Sparse BM25 index over multilingual document chunks."""

    def __init__(self, chunks: Sequence[ChunkRecord], tokenized_corpus: list[list[str]]) -> None:
        self.chunks = list(chunks)
        self.tokenized_corpus = tokenized_corpus
        self._token_sets = [set(tokens) for tokens in tokenized_corpus]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @classmethod
    def from_chunks(cls, chunks: Sequence[ChunkRecord]) -> BM25Index:
        """Build a BM25Index from a sequence of ChunkRecord objects."""
        tokenized = [tokenize_multilingual(chunk.text) for chunk in chunks]
        return cls(chunks, tokenized)

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return top-k matching chunks ranked by BM25 score."""
        if top_k <= 0 or not self.chunks or self._bm25 is None:
            return []
        query_tokens = tokenize_multilingual(query)
        if not query_tokens:
            return []
        query_set = set(query_tokens)
        scores = self._bm25.get_scores(query_tokens)
        candidates: list[tuple[float, int]] = []
        for idx, raw_score in enumerate(scores):
            score = float(raw_score)
            if score > 0.0 or (query_set & self._token_sets[idx]):
                candidates.append((score, idx))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        results: list[ScoredChunk] = []
        for rank, (score, idx) in enumerate(candidates[:top_k], 1):
            results.append(
                ScoredChunk(
                    chunk=self.chunks[idx],
                    score=score,
                    rank=rank,
                    method='bm25',
                    component_scores={'bm25': score},
                    component_ranks={'bm25': rank},
                )
            )
        return results

    def save(self, directory: Path) -> None:
        """Save BM25 chunks and metadata as UTF-8 JSON files."""
        directory.mkdir(parents=True, exist_ok=True)
        save_chunks(directory / 'chunks.jsonl', self.chunks)
        meta = {
            'index_type': 'bm25',
            'chunk_count': len(self.chunks),
            'tokenized_corpus': self.tokenized_corpus,
        }
        temp = directory / 'bm25.json.tmp'
        target = directory / 'bm25.json'
        temp.write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
        temp.replace(target)

    @classmethod
    def load(cls, directory: Path) -> BM25Index:
        """Load a previously saved BM25Index from disk."""
        chunks = load_chunks(directory / 'chunks.jsonl')
        meta_path = directory / 'bm25.json'
        if not meta_path.is_file():
            raise FileNotFoundError(f'BM25 metadata not found: {meta_path}')
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        tokenized = meta.get('tokenized_corpus')
        if not isinstance(tokenized, list) or len(tokenized) != len(chunks):
            raise ValueError('Corrupted BM25 metadata: tokenized_corpus length mismatch')
        return cls(chunks, tokenized)
