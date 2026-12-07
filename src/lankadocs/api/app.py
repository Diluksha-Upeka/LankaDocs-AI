from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from .service import (
    execute_search_with_citations,
    get_runtime_metadata,
    load_manifest_by_id,
    render_pdf_page_png,
)


@dataclass(slots=True)
class AppSettings:
    index_dir: Path = Path(os.getenv('LANKADOCS_INDEX_DIR', 'data/indexes'))
    raw_dir: Path = Path(os.getenv('LANKADOCS_RAW_DIR', 'data/raw'))
    manifest_path: Path = Path(os.getenv('LANKADOCS_MANIFEST_PATH', 'data/manifests/documents.csv'))
    models_config: Path = Path(os.getenv('LANKADOCS_MODELS_CONFIG', 'configs/models.yaml'))
    retrieval_config: Path = Path(os.getenv('LANKADOCS_RETRIEVAL_CONFIG', 'configs/retrieval.yaml'))


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description='Query in Sinhala, Tamil, or English.')
    mode: str = Field(default='hybrid', pattern='^(bm25|dense|hybrid)$')
    model_key: str | None = Field(default=None)
    backend: str = Field(default='local', pattern='^(local|qdrant)$')
    rerank: str = Field(default='none', pattern='^(none|lexical|cross-encoder)$')
    top_k: int = Field(default=5, ge=1, le=50)
    answer_language: str = Field(default='auto', pattern='^(auto|si|ta|en)$')


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create and configure the LankaDocs AI FastAPI application."""
    cfg = settings or AppSettings()
    app = FastAPI(
        title='LankaDocs AI API',
        version='0.1.0',
        description='Multilingual Sri Lankan public document retrieval and citation API.',
    )
    app.state.settings = cfg

    @app.get('/health')
    def health() -> dict[str, Any]:
        meta = get_runtime_metadata(
            models_config=cfg.models_config,
            retrieval_config=cfg.retrieval_config,
            index_dir=cfg.index_dir,
            manifest_path=cfg.manifest_path,
        )
        return {
            'status': 'ok',
            'bm25_ready': meta['bm25_ready'],
            'dense_models_ready': meta['dense_models_ready'],
            'manifest_document_count': meta['manifest_document_count'],
        }

    @app.get('/configs')
    def configs() -> dict[str, Any]:
        return get_runtime_metadata(
            models_config=cfg.models_config,
            retrieval_config=cfg.retrieval_config,
            index_dir=cfg.index_dir,
            manifest_path=cfg.manifest_path,
        )

    @app.post('/search')
    def search(req: SearchRequest) -> dict[str, Any]:
        try:
            return execute_search_with_citations(
                query=req.query,
                index_dir=cfg.index_dir,
                models_config=cfg.models_config,
                retrieval_config=cfg.retrieval_config,
                manifest_path=cfg.manifest_path,
                model_key=req.model_key,
                mode=req.mode,
                top_k=req.top_k,
                backend=req.backend,
                rerank=req.rerank,
                answer_language=req.answer_language,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get('/documents/{document_id}/pages/{page_number}/preview')
    def page_preview(document_id: str, page_number: int, dpi: int = 150) -> Response:
        by_id = load_manifest_by_id(cfg.manifest_path)
        row = by_id.get(document_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f'Document not found in manifest: {document_id}')
        try:
            png_bytes = render_pdf_page_png(
                raw_dir=cfg.raw_dir,
                source_file=row['file_name'].strip(),
                page_number=page_number,
                dpi=max(72, min(dpi, 300)),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(content=png_bytes, media_type='image/png')

    return app


app = create_app()


def main() -> None:
    import uvicorn

    host = os.getenv('LANKADOCS_API_HOST', '127.0.0.1')
    port = int(os.getenv('LANKADOCS_API_PORT', '8000'))
    uvicorn.run('lankadocs.api.app:app', host=host, port=port, reload=False)


if __name__ == '__main__':
    main()
