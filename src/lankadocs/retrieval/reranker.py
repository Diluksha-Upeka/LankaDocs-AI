from __future__ import annotations

from typing import Any, Protocol, Sequence

from ..core import ScoredChunk
from ..indexing.sparse import tokenize_multilingual


class Reranker(Protocol):
    """Protocol for second-stage passage rerankers."""

    @property
    def model_id(self) -> str: ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]: ...


class CrossEncoderReranker:
    """Lazy-loading multilingual CrossEncoder reranker."""

    def __init__(
        self,
        model_name: str = 'BAAI/bge-reranker-v2-m3',
        max_length: int = 512,
        batch_size: int = 16,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device
        self._model: Any = None

    @property
    def model_id(self) -> str:
        return self.model_name

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=self.device,
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        if top_k <= 0 or not candidates:
            return []
        pairs = [(query, item.chunk.text) for item in candidates]
        raw_scores = self._get_model().predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scored = sorted(
            zip(candidates, raw_scores, strict=False),
            key=lambda pair: (-float(pair[1]), pair[0].rank),
        )
        results: list[ScoredChunk] = []
        for rank, (item, raw_score) in enumerate(scored[:top_k], 1):
            score = float(raw_score)
            comp_scores = dict(item.component_scores)
            comp_scores['rerank'] = score
            comp_ranks = dict(item.component_ranks)
            comp_ranks['rerank'] = rank
            results.append(
                ScoredChunk(
                    chunk=item.chunk,
                    score=score,
                    rank=rank,
                    method='rerank',
                    component_scores=comp_scores,
                    component_ranks=comp_ranks,
                )
            )
        return results


class LexicalOverlapReranker:
    """Deterministic multilingual token-overlap reranker for offline baselines and tests."""

    model_id = 'lexical-overlap'

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        if top_k <= 0 or not candidates:
            return []
        q_tokens = set(tokenize_multilingual(query))
        query_norm = query.strip().lower()
        scored: list[tuple[float, ScoredChunk]] = []
        for item in candidates:
            d_tokens = set(tokenize_multilingual(item.chunk.text))
            if not q_tokens or not d_tokens:
                overlap = 0.0
            else:
                overlap = len(q_tokens & d_tokens) / len(q_tokens)
            phrase_bonus = 0.25 if query_norm and query_norm in item.chunk.text.lower() else 0.0
            score = overlap + phrase_bonus + (0.01 / max(item.rank, 1))
            scored.append((score, item))
        scored.sort(key=lambda pair: (-pair[0], pair[1].rank))
        results: list[ScoredChunk] = []
        for rank, (score, item) in enumerate(scored[:top_k], 1):
            comp_scores = dict(item.component_scores)
            comp_scores['rerank'] = score
            comp_ranks = dict(item.component_ranks)
            comp_ranks['rerank'] = rank
            results.append(
                ScoredChunk(
                    chunk=item.chunk,
                    score=score,
                    rank=rank,
                    method='rerank',
                    component_scores=comp_scores,
                    component_ranks=comp_ranks,
                )
            )
        return results
