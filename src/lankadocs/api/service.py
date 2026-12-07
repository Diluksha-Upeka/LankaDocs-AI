from __future__ import annotations

from pathlib import Path
from typing import Any

from ..cli_retrieval import load_retrieval_config, run_search
from ..indexing import Embedder, load_model_configs
from ..ingestion import load_manifest
from ..retrieval import Reranker

INSUFFICIENT_EVIDENCE_MESSAGE = (
    'I could not find sufficient evidence in the indexed documents to answer this question.'
)


def load_manifest_by_id(manifest_path: Path) -> dict[str, dict[str, str]]:
    """Load manifest rows keyed by ``document_id`` if the manifest exists."""
    if not manifest_path.is_file():
        return {}
    by_file = load_manifest(manifest_path)
    return {row['document_id'].strip(): row for row in by_file.values()}


def render_pdf_page_png(
    raw_dir: Path,
    source_file: str,
    page_number: int,
    dpi: int = 150,
) -> bytes:
    """Render a 1-indexed PDF page to PNG bytes for citation preview."""
    import fitz

    safe_name = Path(source_file).name
    if safe_name != source_file or not safe_name:
        raise ValueError(f'Invalid source filename: {source_file}')
    pdf_path = raw_dir / safe_name
    if not pdf_path.is_file():
        raise FileNotFoundError(f'Source PDF not found: {pdf_path}')
    if page_number < 1:
        raise ValueError('Page number must be >= 1')

    with fitz.open(pdf_path) as document:
        if page_number > len(document):
            raise ValueError(
                f'Page {page_number} out of range for {safe_name} ({len(document)} pages)'
            )
        page = document[page_number - 1]
        pixmap = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
        return pixmap.tobytes('png')


def execute_search_with_citations(
    *,
    query: str,
    index_dir: Path,
    models_config: Path,
    retrieval_config: Path | None = None,
    manifest_path: Path = Path('data/manifests/documents.csv'),
    model_key: str | None = None,
    mode: str = 'hybrid',
    top_k: int = 5,
    backend: str = 'local',
    rerank: str = 'none',
    answer_language: str = 'auto',
    embedder: Embedder | None = None,
    reranker_override: Reranker | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Run retrieval, attach manifest provenance/citations, and evaluate sufficiency."""
    payload = run_search(
        query=query,
        index_dir=index_dir,
        models_config=models_config,
        retrieval_config=retrieval_config,
        model_key=model_key,
        mode=mode,
        top_k=top_k,
        backend=backend,
        rerank=rerank,
        embedder=embedder,
        reranker_override=reranker_override,
        device=device,
    )
    by_id = load_manifest_by_id(manifest_path)

    citations: list[dict[str, Any]] = []
    for item in payload['results']:
        chunk = item['chunk']
        meta = by_id.get(chunk['document_id'], {})
        title = (meta.get('title') or '').strip() or chunk['source_file']
        citation_num = int(item['rank'])
        citation = {
            'citation_number': citation_num,
            'document_id': chunk['document_id'],
            'title': title,
            'publisher': (meta.get('publisher') or '').strip(),
            'publication_date': (meta.get('publication_date') or '').strip(),
            'source_url': (meta.get('source_url') or '').strip(),
            'license': (meta.get('license') or '').strip(),
            'source_file': chunk['source_file'],
            'page_number': chunk['page_number'],
            'language': chunk['language'],
            'extraction_method': chunk['extraction_method'],
            'score': item['score'],
            'label': f"[{citation_num}] {title} (p.{chunk['page_number']})",
        }
        item['citation'] = citation
        citations.append(citation)

    sufficient = bool(payload['confidence']['sufficient'])
    model_label = payload['model_id'] or 'bm25-only'
    rerank_label = payload['reranker'] or 'none'
    payload['answer_language'] = answer_language
    payload['experiment_id'] = (
        f"{payload['mode']} | model={model_label} | backend={backend} | rerank={rerank_label}"
    )
    payload['citations'] = citations if sufficient else []
    payload['refusal_message'] = None if sufficient else INSUFFICIENT_EVIDENCE_MESSAGE
    return payload


def get_runtime_metadata(
    *,
    models_config: Path = Path('configs/models.yaml'),
    retrieval_config: Path = Path('configs/retrieval.yaml'),
    index_dir: Path = Path('data/indexes'),
    manifest_path: Path = Path('data/manifests/documents.csv'),
) -> dict[str, Any]:
    """Return available embedding models, retrieval defaults, and index status."""
    models_data = load_model_configs(models_config) if models_config.is_file() else {}
    retrieval_data = load_retrieval_config(retrieval_config) if retrieval_config.is_file() else {}
    manifest_docs = load_manifest_by_id(manifest_path)

    embedding_models = {
        key: {
            'model_name': cfg.model_name,
            'purpose': cfg.purpose,
            'query_prefix': cfg.query_prefix,
            'passage_prefix': cfg.passage_prefix,
        }
        for key, cfg in (models_data.get('embedding_models') or {}).items()
    }
    return {
        'default_embedding_model': models_data.get('default_embedding_model'),
        'default_reranker': models_data.get('default_reranker'),
        'embedding_models': embedding_models,
        'rerankers': models_data.get('rerankers') or {},
        'retrieval_defaults': retrieval_data,
        'bm25_ready': (index_dir / 'bm25' / 'bm25.json').is_file(),
        'dense_models_ready': sorted(
            p.name for p in (index_dir / 'dense').iterdir() if p.is_dir()
        )
        if (index_dir / 'dense').is_dir()
        else [],
        'manifest_document_count': len(manifest_docs),
    }
