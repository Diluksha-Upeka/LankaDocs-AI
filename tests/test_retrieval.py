from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from lankadocs.cli_retrieval import build_indexes, index_main, run_search, search_main
from lankadocs.core import ChunkRecord, ScoredChunk
from lankadocs.indexing import BM25Index, DenseIndex, save_chunks
from lankadocs.retrieval import (
    ConfidencePolicy,
    CrossEncoderReranker,
    HybridRetriever,
    LexicalOverlapReranker,
    assess_evidence,
    reciprocal_rank_fusion,
)


class SimpleEmbedder:
    model_id = 'simple-test'

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            low = text.lower()
            vectors.append(
                [
                    1.0 if 'university' in low or 'විශ්වවිද්‍යාල' in low else 0.0,
                    1.0 if 'gazette' in low or 'circular' in low else 0.0,
                    1.0 if 'budget' in low or 'tax' in low else 0.0,
                ]
            )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode(queries)

    def encode_passages(self, passages: Sequence[str]) -> np.ndarray:
        return self._encode(passages)


def _chunks() -> list[ChunkRecord]:
    return [
        ChunkRecord('c1', 'doc-1', 1, 'University admissions handbook and student rules.', 'en', 'native', 'a.pdf', 0, 48),
        ChunkRecord('c2', 'doc-1', 2, 'University gazette circular on scholarship eligibility.', 'en', 'native', 'a.pdf', 0, 54),
        ChunkRecord('c3', 'doc-2', 5, 'Annual budget and tax revenue circular from treasury.', 'en', 'native', 'b.pdf', 0, 53),
    ]


def test_reciprocal_rank_fusion_scores_and_ordering() -> None:
    chunks = _chunks()
    bm25_hits = [
        ScoredChunk(chunks[0], 3.0, 1, 'bm25'),
        ScoredChunk(chunks[1], 2.0, 2, 'bm25'),
    ]
    dense_hits = [
        ScoredChunk(chunks[1], 0.9, 1, 'dense'),
        ScoredChunk(chunks[2], 0.4, 2, 'dense'),
    ]
    fused = reciprocal_rank_fusion(
        [('bm25', bm25_hits, 1.0), ('dense', dense_hits, 1.0)],
        k=60,
        top_k=3,
    )
    assert fused[0].chunk.chunk_id == 'c2'
    expected_c2 = (1.0 / 62) + (1.0 / 61)
    assert fused[0].score == pytest.approx(expected_c2)
    assert fused[0].component_ranks == {'bm25': 2, 'dense': 1}


def test_hybrid_retriever_modes_and_rerankers(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = _chunks()
    embedder = SimpleEmbedder()
    bm25 = BM25Index.from_chunks(chunks)
    dense = DenseIndex.from_chunks(chunks, embedder, backend='local')
    retriever = HybridRetriever(
        bm25_index=bm25,
        dense_index=dense,
        embedder=embedder,
        reranker=LexicalOverlapReranker(),
    )

    bm25_only = retriever.retrieve('treasury tax', mode='bm25', top_k=2, use_reranker=False)
    assert bm25_only[0].chunk.chunk_id == 'c3'

    dense_only = retriever.retrieve('university gazette', mode='dense', top_k=2, use_reranker=False)
    assert dense_only[0].chunk.chunk_id == 'c2'

    hybrid_reranked = retriever.retrieve('university gazette circular', mode='hybrid', top_k=2, use_reranker=True)
    assert hybrid_reranked[0].chunk.chunk_id == 'c2'
    assert hybrid_reranked[0].method == 'rerank'

    class FakeCrossEncoder:
        def __init__(self, model_name: str, **_: object) -> None:
            self.model_name = model_name

        def predict(self, pairs: list[tuple[str, str]], **_: object) -> list[float]:
            return [0.95 if 'scholarship' in doc else 0.1 for _, doc in pairs]

    fake_mod = types.ModuleType('sentence_transformers')
    fake_mod.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, 'sentence_transformers', fake_mod)

    ce = CrossEncoderReranker()
    ce_hits = ce.rerank('scholarship', bm25.search('university', top_k=2), top_k=2)
    assert ce_hits[0].chunk.chunk_id == 'c2'
    assert ce_hits[0].score == pytest.approx(0.95)


def test_confidence_policy_sufficiency_and_refusal_reasons() -> None:
    chunks = _chunks()
    assert not assess_evidence([], ConfidencePolicy()).sufficient

    low_score = [ScoredChunk(chunks[0], 0.005, 1, 'hybrid_rrf')]
    res_low = assess_evidence(low_score, ConfidencePolicy(min_top_score=0.02))
    assert not res_low.sufficient
    assert 'below threshold' in res_low.reason

    narrow_gap = [
        ScoredChunk(chunks[0], 0.80, 1, 'rerank'),
        ScoredChunk(chunks[1], 0.78, 2, 'rerank'),
    ]
    res_gap = assess_evidence(narrow_gap, ConfidencePolicy(min_top_score=0.5, min_score_gap=0.1))
    assert not res_gap.sufficient
    assert 'gap' in res_gap.reason

    one_page = [
        ScoredChunk(chunks[0], 0.90, 1, 'rerank'),
        ScoredChunk(chunks[1], 0.70, 2, 'rerank'),
    ]
    res_pages = assess_evidence(
        one_page,
        ConfidencePolicy(min_top_score=0.5, min_supporting_chunks=2, min_distinct_pages=2),
    )
    assert res_pages.sufficient


def test_index_and_search_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    chunks_path = tmp_path / 'chunks.jsonl'
    index_dir = tmp_path / 'indexes'
    save_chunks(chunks_path, _chunks())

    summary = build_indexes(
        chunks_path=chunks_path,
        index_dir=index_dir,
        models_config=Path('configs/models.yaml'),
        embedder=SimpleEmbedder(),
        backend='local',
    )
    assert summary['chunks'] == 3

    payload = run_search(
        query='university gazette circular',
        index_dir=index_dir,
        models_config=Path('configs/models.yaml'),
        retrieval_config=Path('configs/retrieval.yaml'),
        mode='hybrid',
        rerank='lexical',
        embedder=SimpleEmbedder(),
    )
    assert payload['results'][0]['chunk']['chunk_id'] == 'c2'
    assert payload['confidence']['sufficient'] is True

    bm25_cli_code = index_main(['--chunks', str(chunks_path), '--index-dir', str(index_dir), '--bm25-only', '--json'])
    assert bm25_cli_code == 0
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary['chunks'] == 3

    search_code = search_main(
        ['treasury budget', '--index-dir', str(index_dir), '--mode', 'bm25', '--rerank', 'lexical', '--json']
    )
    assert search_code == 0
    search_payload = json.loads(capsys.readouterr().out)
    assert search_payload['results'][0]['chunk']['chunk_id'] == 'c3'

    bad_code = search_main(['query', '--index-dir', str(tmp_path / 'missing'), '--mode', 'bm25'])
    assert bad_code == 1
    assert 'Error:' in capsys.readouterr().err
