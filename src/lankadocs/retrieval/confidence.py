from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from ..core import ScoredChunk


@dataclass(frozen=True, slots=True)
class ConfidencePolicy:
    """Explicit evidence sufficiency thresholds for retrieval-backed answering."""

    min_top_score: float = 0.01
    min_score_gap: float = 0.0
    min_supporting_chunks: int = 1
    min_distinct_pages: int = 1
    supporting_score_floor: float | None = None


@dataclass(frozen=True, slots=True)
class ConfidenceAssessment:
    """Result of evaluating retrieved evidence against a ConfidencePolicy."""

    sufficient: bool
    reason: str
    top_score: float
    score_gap: float
    supporting_chunks: int
    distinct_pages: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_evidence(
    results: Sequence[ScoredChunk],
    policy: ConfidencePolicy | None = None,
) -> ConfidenceAssessment:
    """Assess whether retrieved chunks meet explicit sufficiency thresholds."""
    cfg = policy or ConfidencePolicy()
    if not results:
        return ConfidenceAssessment(
            sufficient=False,
            reason='No candidate chunks were retrieved.',
            top_score=0.0,
            score_gap=0.0,
            supporting_chunks=0,
            distinct_pages=0,
        )

    top_score = float(results[0].score)
    second_score = float(results[1].score) if len(results) > 1 else 0.0
    score_gap = top_score - second_score if len(results) > 1 else top_score
    floor = cfg.supporting_score_floor if cfg.supporting_score_floor is not None else cfg.min_top_score * 0.5
    supporting = [item for item in results if float(item.score) >= floor]
    distinct_pages = len({(item.chunk.document_id, item.chunk.page_number) for item in supporting})

    if top_score < cfg.min_top_score:
        reason = f'Top retrieval score {top_score:.4f} is below threshold {cfg.min_top_score:.4f}.'
        sufficient = False
    elif len(results) > 1 and score_gap < cfg.min_score_gap:
        reason = f'Top score gap {score_gap:.4f} is below threshold {cfg.min_score_gap:.4f}.'
        sufficient = False
    elif len(supporting) < cfg.min_supporting_chunks:
        reason = (
            f'Only {len(supporting)} supporting chunk(s) meet floor {floor:.4f}; '
            f'need {cfg.min_supporting_chunks}.'
        )
        sufficient = False
    elif distinct_pages < cfg.min_distinct_pages:
        reason = f'Evidence spans {distinct_pages} page(s); need {cfg.min_distinct_pages}.'
        sufficient = False
    else:
        reason = 'Retrieved evidence satisfies sufficiency thresholds.'
        sufficient = True

    return ConfidenceAssessment(
        sufficient=sufficient,
        reason=reason,
        top_score=top_score,
        score_gap=score_gap,
        supporting_chunks=len(supporting),
        distinct_pages=distinct_pages,
    )
