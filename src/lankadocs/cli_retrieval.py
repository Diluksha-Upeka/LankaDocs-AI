from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

from .indexing import (
    BM25Index,
    DenseIndex,
    Embedder,
    SentenceTransformerEmbedder,
    get_model_config,
    load_chunks,
    load_model_configs,
)
from .retrieval import (
    ConfidencePolicy,
    CrossEncoderReranker,
    HybridRetriever,
    LexicalOverlapReranker,
    Reranker,
    assess_evidence,
)


def load_retrieval_config(path: Path) -> dict[str, Any]:
    """Load retrieval and confidence settings from a YAML config file."""
    if not path.is_file():
        raise FileNotFoundError(f'Retrieval config not found: {path}')
    return yaml.safe_load(path.read_text(encoding='utf-8')) or {}


def build_indexes(
    *,
    chunks_path: Path,
    index_dir: Path,
    models_config: Path,
    model_key: str | None = None,
    backend: str = 'local',
    build_bm25: bool = True,
    build_dense: bool = True,
    embedder: Embedder | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Build and persist sparse BM25 and/or dense vector indexes from chunks.jsonl."""
    chunks = load_chunks(chunks_path)
    summary: dict[str, Any] = {'chunks': len(chunks), 'index_dir': str(index_dir)}

    if build_bm25:
        bm25 = BM25Index.from_chunks(chunks)
        bm25_dir = index_dir / 'bm25'
        bm25.save(bm25_dir)
        summary['bm25_dir'] = str(bm25_dir)

    if build_dense:
        if embedder is None:
            cfg = get_model_config(models_config, model_key)
            embedder = SentenceTransformerEmbedder(cfg, device=device)
        dense_dir = index_dir / 'dense' / embedder.model_id
        qdrant_path = dense_dir / 'qdrant' if backend == 'qdrant' else None
        with DenseIndex.from_chunks(
            chunks,
            embedder,
            backend=backend,
            qdrant_path=qdrant_path,
        ) as dense:
            dense.save(dense_dir)
        summary['dense_dir'] = str(dense_dir)
        summary['model_id'] = embedder.model_id
        summary['backend'] = backend

    return summary


def build_index_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='lankadocs-index',
        description='Build BM25 and dense vector indexes from processed chunks.jsonl.',
    )
    parser.add_argument('--chunks', type=Path, default=Path('data/processed/chunks.jsonl'))
    parser.add_argument('--index-dir', type=Path, default=Path('data/indexes'))
    parser.add_argument('--models-config', type=Path, default=Path('configs/models.yaml'))
    parser.add_argument('--model', default=None, help='Embedding model key from models.yaml.')
    parser.add_argument('--backend', choices=['local', 'qdrant'], default='local')
    parser.add_argument('--bm25-only', action='store_true', help='Build only the BM25 sparse index.')
    parser.add_argument('--dense-only', action='store_true', help='Build only the dense index.')
    parser.add_argument('--device', default=None, help='Torch device for embedding model.')
    parser.add_argument('--json', action='store_true', help='Print JSON summary.')
    return parser


def index_main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building BM25 and dense indexes."""
    args = build_index_parser().parse_args(argv)
    if args.bm25_only and args.dense_only:
        print('Error: --bm25-only and --dense-only cannot be combined.', file=sys.stderr)
        return 1
    try:
        summary = build_indexes(
            chunks_path=args.chunks,
            index_dir=args.index_dir,
            models_config=args.models_config,
            model_key=args.model,
            backend=args.backend,
            build_bm25=not args.dense_only,
            build_dense=not args.bm25_only,
            device=args.device,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(f"Indexed {summary['chunks']} chunk(s) into {summary['index_dir']}")
    return 0


def build_search_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='lankadocs-search',
        description='Search indexed multilingual LankaDocs chunks.',
    )
    parser.add_argument('query', help='Search query in Sinhala, Tamil, or English.')
    parser.add_argument('--index-dir', type=Path, default=Path('data/indexes'))
    parser.add_argument('--models-config', type=Path, default=Path('configs/models.yaml'))
    parser.add_argument('--retrieval-config', type=Path, default=Path('configs/retrieval.yaml'))
    parser.add_argument('--model', default=None, help='Embedding model key from models.yaml.')
    parser.add_argument('--mode', choices=['bm25', 'dense', 'hybrid'], default=None)
    parser.add_argument('--top-k', type=int, default=None)
    parser.add_argument('--backend', choices=['local', 'qdrant'], default=None)
    parser.add_argument(
        '--rerank',
        choices=['none', 'cross-encoder', 'lexical'],
        default=None,
        help='Optional second-stage reranker.',
    )
    parser.add_argument('--device', default=None, help='Torch device for models.')
    parser.add_argument('--json', action='store_true', help='Print JSON search output.')
    return parser


def _resolve_reranker(
    choice: str,
    models_cfg: dict[str, Any],
    device: str | None,
) -> Reranker | None:
    if choice == 'none':
        return None
    if choice == 'lexical':
        return LexicalOverlapReranker()
    default_key = models_cfg.get('default_reranker')
    rerankers = models_cfg.get('rerankers') or {}
    spec = rerankers.get(default_key, {}) if default_key else {}
    return CrossEncoderReranker(
        model_name=str(spec.get('model_name', 'BAAI/bge-reranker-v2-m3')),
        max_length=int(spec.get('max_length', 512)),
        batch_size=int(spec.get('batch_size', 16)),
        device=device,
    )


def run_search(
    *,
    query: str,
    index_dir: Path,
    models_config: Path,
    retrieval_config: Path | None = None,
    model_key: str | None = None,
    mode: str | None = None,
    top_k: int | None = None,
    backend: str | None = None,
    rerank: str | None = None,
    embedder: Embedder | None = None,
    reranker_override: Reranker | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Execute search against saved indexes and assess evidence confidence."""
    cfg = load_retrieval_config(retrieval_config) if retrieval_config and retrieval_config.is_file() else {}
    ret_cfg = cfg.get('retrieval') or {}
    conf_cfg = cfg.get('confidence') or {}

    resolved_mode = mode or str(ret_cfg.get('mode', 'hybrid'))
    resolved_top_k = top_k if top_k is not None else int(ret_cfg.get('top_k', 5))
    resolved_backend = backend or str(cfg.get('vector_backend', 'local'))
    pool = int(ret_cfg.get('candidate_pool', 20))
    rrf_k = int(ret_cfg.get('rrf_k', 60))
    bm25_weight = float(ret_cfg.get('bm25_weight', 1.0))
    dense_weight = float(ret_cfg.get('dense_weight', 1.0))

    bm25_index = BM25Index.load(index_dir / 'bm25') if resolved_mode in {'bm25', 'hybrid'} else None
    dense_index: DenseIndex | None = None
    active_embedder = embedder
    models_cfg = load_model_configs(models_config) if models_config.is_file() else {}

    if resolved_mode in {'dense', 'hybrid'}:
        if active_embedder is None:
            model_cfg = get_model_config(models_config, model_key)
            active_embedder = SentenceTransformerEmbedder(model_cfg, device=device)
        dense_dir = index_dir / 'dense' / active_embedder.model_id
        dense_index = DenseIndex.load(dense_dir, backend=resolved_backend)

    active_reranker = reranker_override
    if active_reranker is None:
        rerank_choice = rerank or ('cross-encoder' if ret_cfg.get('use_reranker') else 'none')
        active_reranker = _resolve_reranker(rerank_choice, models_cfg, device)

    try:
        retriever = HybridRetriever(
            bm25_index=bm25_index,
            dense_index=dense_index,
            embedder=active_embedder,
            reranker=active_reranker,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
            candidate_pool=pool,
        )
        hits = retriever.retrieve(
            query,
            mode=resolved_mode,
            top_k=resolved_top_k,
            use_reranker=active_reranker is not None,
        )
    finally:
        if dense_index is not None:
            dense_index.close()

    policy = ConfidencePolicy(
        min_top_score=float(conf_cfg.get('min_top_score', 0.01)),
        min_score_gap=float(conf_cfg.get('min_score_gap', 0.0)),
        min_supporting_chunks=int(conf_cfg.get('min_supporting_chunks', 1)),
        min_distinct_pages=int(conf_cfg.get('min_distinct_pages', 1)),
    )
    assessment = assess_evidence(hits, policy)
    return {
        'query': query,
        'mode': resolved_mode,
        'model_id': active_embedder.model_id if active_embedder else None,
        'reranker': active_reranker.model_id if active_reranker else None,
        'confidence': assessment.to_dict(),
        'results': [hit.to_dict() for hit in hits],
    }


def search_main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for querying indexed chunks."""
    args = build_search_parser().parse_args(argv)
    try:
        payload = run_search(
            query=args.query,
            index_dir=args.index_dir,
            models_config=args.models_config,
            retrieval_config=args.retrieval_config,
            model_key=args.model,
            mode=args.mode,
            top_k=args.top_k,
            backend=args.backend,
            rerank=args.rerank,
            device=args.device,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        conf = payload['confidence']
        print(f"Mode: {payload['mode']} | Sufficient: {conf['sufficient']} ({conf['reason']})")
        for hit in payload['results']:
            chunk = hit['chunk']
            snippet = chunk['text'][:120].replace('\n', ' ')
            print(
                f"#{hit['rank']} [{hit['score']:.4f}] "
                f"{chunk['document_id']} p.{chunk['page_number']} ({chunk['language']}): {snippet}"
            )
    return 0
