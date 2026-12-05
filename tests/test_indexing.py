from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from lankadocs.core import ChunkRecord
from lankadocs.indexing import (
    BM25Index,
    DenseIndex,
    EmbeddingModelConfig,
    SentenceTransformerEmbedder,
    get_model_config,
    load_chunks,
    load_model_configs,
    save_chunks,
    tokenize_multilingual,
)


class KeywordEmbedder:
    """Deterministic 4-D embedder for testing dense & Qdrant retrieval offline."""

    model_id = 'test-keyword'
    _axes = (
        ('sinhala', 'ශ්‍රී', 'ලංකා', 'විශ්වවිද්‍යාල'),
        ('tamil', 'இலங்கை', 'பல்கலைக்கழகம்', 'அறிவித்தல்'),
        ('circular', 'gazette', 'ministry', 'admission'),
        ('budget', 'finance', 'treasury', 'tax'),
    )

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lowered = text.lower()
            vec = [sum(1.0 for kw in group if kw in lowered) for group in self._axes]
            if not any(vec):
                vec = [0.1, 0.1, 0.1, 0.1]
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode(queries)

    def encode_passages(self, passages: Sequence[str]) -> np.ndarray:
        return self._encode(passages)


def _sample_chunks() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id='c-si',
            document_id='doc-si',
            page_number=1,
            text='ශ්‍රී ලංකා විශ්වවිද්‍යාල ප්‍රතිපාදන කොමිෂන් සභාවේ ප්‍රවේශ අත්පොත.',
            language='si',
            extraction_method='native',
            source_file='si.pdf',
            start_character=0,
            end_character=66,
        ),
        ChunkRecord(
            chunk_id='c-ta',
            document_id='doc-ta',
            page_number=2,
            text='இலங்கை பல்கலைக்கழக அனுமதி மற்றும் வர்த்தமானி அறிவித்தல்.',
            language='ta',
            extraction_method='ocr',
            source_file='ta.pdf',
            start_character=0,
            end_character=56,
        ),
        ChunkRecord(
            chunk_id='c-en',
            document_id='doc-en',
            page_number=4,
            text='Ministry of Education gazette circular on university admission rules.',
            language='en',
            extraction_method='native',
            source_file='en.pdf',
            start_character=0,
            end_character=69,
        ),
        ChunkRecord(
            chunk_id='c-fin',
            document_id='doc-fin',
            page_number=7,
            text='Treasury budget circular regarding annual tax administration.',
            language='en',
            extraction_method='native',
            source_file='fin.pdf',
            start_character=0,
            end_character=61,
        ),
    ]


def test_tokenize_multilingual_preserves_sinhala_and_tamil_clusters() -> None:
    tokens = tokenize_multilingual('ශ්‍රී ලංකා இலங்கை Circular-2026!')
    assert 'ශ්\u200dරී' in tokens
    assert 'ලංකා' in tokens
    assert 'இலங்கை' in tokens
    assert 'circular' in tokens
    assert '2026' in tokens


def test_bm25_index_search_and_persistence(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    index = BM25Index.from_chunks(chunks)

    si_hits = index.search('ශ්‍රී ලංකා', top_k=2)
    assert si_hits[0].chunk.chunk_id == 'c-si'

    ta_hits = index.search('இலங்கை அறிவித்தல்', top_k=2)
    assert ta_hits[0].chunk.chunk_id == 'c-ta'

    assert index.search('nonexistent_xyz_term', top_k=2) == []

    save_dir = tmp_path / 'bm25'
    index.save(save_dir)
    reloaded = BM25Index.load(save_dir)
    en_hits = reloaded.search('university admission gazette', top_k=2)
    assert en_hits[0].chunk.chunk_id == 'c-en'


def test_chunks_jsonl_roundtrip(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    target = tmp_path / 'chunks.jsonl'
    save_chunks(target, chunks)
    loaded = load_chunks(target)
    assert loaded == chunks


def test_load_model_configs_and_e5_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = Path('configs/models.yaml')
    loaded = load_model_configs(cfg_path)
    assert loaded['default_embedding_model'] == 'bge-m3'
    e5 = get_model_config(cfg_path, 'e5-base')
    assert e5.query_prefix == 'query: '
    assert e5.passage_prefix == 'passage: '

    with pytest.raises(ValueError, match='Unknown embedding model'):
        get_model_config(cfg_path, 'missing-model')

    recorded: list[list[str]] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name: str, device: str | None = None) -> None:
            self.model_name = model_name
            self.device = device

        def encode(self, texts: list[str], **_: object) -> np.ndarray:
            recorded.append(list(texts))
            return np.ones((len(texts), 3), dtype=np.float32)

    fake_mod = types.ModuleType('sentence_transformers')
    fake_mod.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, 'sentence_transformers', fake_mod)

    embedder = SentenceTransformerEmbedder(
        EmbeddingModelConfig(
            key='e5-base',
            model_name='intfloat/multilingual-e5-base',
            query_prefix='query: ',
            passage_prefix='passage: ',
        )
    )
    q_vecs = embedder.encode_queries(['hello'])
    p_vecs = embedder.encode_passages(['world'])
    assert q_vecs.shape == (1, 3)
    assert p_vecs.shape == (1, 3)
    assert recorded == [['query: hello'], ['passage: world']]


@pytest.mark.parametrize('backend', ['local', 'qdrant'])
def test_dense_index_local_and_qdrant_roundtrip(tmp_path: Path, backend: str) -> None:
    chunks = _sample_chunks()
    embedder = KeywordEmbedder()
    save_dir = tmp_path / f'dense_{backend}'
    qdrant_path = save_dir / 'qdrant' if backend == 'qdrant' else None

    with DenseIndex.from_chunks(
        chunks,
        embedder,
        backend=backend,
        qdrant_path=qdrant_path,
    ) as index:
        hits = index.search('gazette ministry admission', embedder, top_k=2)
        assert hits[0].chunk.chunk_id == 'c-en'
        index.save(save_dir)

    with DenseIndex.load(save_dir, backend=backend) as reloaded:
        budget_hits = reloaded.search('treasury budget tax', embedder, top_k=2)
        assert budget_hits[0].chunk.chunk_id == 'c-fin'
