from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ..core import ChunkRecord, ScoredChunk
from ..indexing.dense import DenseIndex, Embedder
from ..indexing.sparse import BM25Index
from .reranker import Reranker


@dataclass(slots=True)
class _FusedAccumulator:
    chunk: ChunkRecord
    score: float = 0.0
    best_rank: int = 10**9
    component_scores: dict[str, float] = field(default_factory=dict)
    component_ranks: dict[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[tuple[str, Sequence[ScoredChunk], float]],
    k: int = 60,
    top_k: int | None = None,
) -> list[ScoredChunk]:
    """Combine multiple ranked result lists with Reciprocal Rank Fusion (RRF)."""
    if k <= 0:
        raise ValueError('RRF constant k must be positive')
    accumulators: dict[str, _FusedAccumulator] = {}
    for label, results, weight in ranked_lists:
        if weight < 0:
            raise ValueError(f'RRF weight for {label} must be non-negative')
        for item in results:
            cid = item.chunk.chunk_id
            acc = accumulators.get(cid)
            if acc is None:
                acc = _FusedAccumulator(chunk=item.chunk)
                accumulators[cid] = acc
            acc.score += weight / (k + item.rank)
            acc.best_rank = min(acc.best_rank, item.rank)
            acc.component_scores[label] = item.score
            acc.component_ranks[label] = item.rank

    ordered = sorted(
        accumulators.values(),
        key=lambda item: (-item.score, item.best_rank, item.chunk.chunk_id),
    )
    if top_k is not None:
        ordered = ordered[: max(top_k, 0)]
    return [
        ScoredChunk(
            chunk=acc.chunk,
            score=acc.score,
            rank=rank,
            method='hybrid_rrf',
            component_scores=acc.component_scores,
            component_ranks=acc.component_ranks,
        )
        for rank, acc in enumerate(ordered, 1)
    ]


class HybridRetriever:
    """Unified retriever supporting BM25, dense, hybrid RRF, and optional reranking."""

    def __init__(
        self,
        *,
        bm25_index: BM25Index | None = None,
        dense_index: DenseIndex | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_pool: int = 20,
    ) -> None:
        self.bm25_index = bm25_index
        self.dense_index = dense_index
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidate_pool = candidate_pool

    def retrieve(
        self,
        query: str,
        *,
        mode: str = 'hybrid',
        top_k: int = 5,
        use_reranker: bool | None = None,
        candidate_pool: int | None = None,
    ) -> list[ScoredChunk]:
        """Retrieve ranked chunks using ``bm25``, ``dense``, or ``hybrid`` mode."""
        if mode not in {'bm25', 'dense', 'hybrid'}:
            raise ValueError(f'Unsupported retrieval mode: {mode}')
        if top_k <= 0 or not query.strip():
            return []

        pool = max(top_k, candidate_pool if candidate_pool is not None else self.candidate_pool)
        should_rerank = self.reranker is not None if use_reranker is None else use_reranker
        if should_rerank and self.reranker is None:
            raise ValueError('Reranking requested but no reranker is configured')

        fetch_k = pool if should_rerank else top_k

        if mode == 'bm25':
            if self.bm25_index is None:
                raise ValueError('BM25 mode requires a bm25_index')
            candidates = self.bm25_index.search(query, top_k=fetch_k)
        elif mode == 'dense':
            if self.dense_index is None or self.embedder is None:
                raise ValueError('Dense mode requires both dense_index and embedder')
            candidates = self.dense_index.search(query, self.embedder, top_k=fetch_k)
        else:
            if self.bm25_index is None or self.dense_index is None or self.embedder is None:
                raise ValueError('Hybrid mode requires bm25_index, dense_index, and embedder')
            bm25_hits = self.bm25_index.search(query, top_k=pool)
            dense_hits = self.dense_index.search(query, self.embedder, top_k=pool)
            candidates = reciprocal_rank_fusion(
                [
                    ('bm25', bm25_hits, self.bm25_weight),
                    (f'dense:{self.dense_index.model_id}', dense_hits, self.dense_weight),
                ],
                k=self.rrf_k,
                top_k=fetch_k,
            )

        if should_rerank and self.reranker is not None:
            return self.reranker.rerank(query, candidates, top_k=top_k)
        return candidates[:top_k]
