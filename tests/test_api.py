from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from lankadocs.api import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    AppSettings,
    create_app,
    render_pdf_page_png,
)
from lankadocs.core import ChunkRecord
from lankadocs.indexing import BM25Index


def _setup_workspace(tmp_path: Path) -> AppSettings:
    raw_dir = tmp_path / 'raw'
    index_dir = tmp_path / 'indexes'
    manifest_path = tmp_path / 'documents.csv'
    raw_dir.mkdir(parents=True)

    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 72, 520, 720), 'Sri Lanka University Admissions Circular 2026.')
    doc.save(raw_dir / 'admissions.pdf')
    doc.close()

    with manifest_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                'document_id',
                'file_name',
                'title',
                'publisher',
                'publication_date',
                'languages',
                'source_url',
                'license',
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                'document_id': 'ugc-2026',
                'file_name': 'admissions.pdf',
                'title': 'UGC Admissions Handbook 2026',
                'publisher': 'University Grants Commission',
                'publication_date': '2026-01-15',
                'languages': 'en',
                'source_url': 'https://example.org/admissions.pdf',
                'license': 'public-domain',
            }
        )

    chunks = [
        ChunkRecord(
            chunk_id='c-ugc-1',
            document_id='ugc-2026',
            page_number=1,
            text='Sri Lanka University Admissions Circular 2026 and student eligibility.',
            language='en',
            extraction_method='native',
            source_file='admissions.pdf',
            start_character=0,
            end_character=69,
        )
    ]
    BM25Index.from_chunks(chunks).save(index_dir / 'bm25')

    retrieval_cfg = tmp_path / 'retrieval.yaml'
    retrieval_cfg.write_text(
        'vector_backend: local\n'
        'retrieval:\n  mode: bm25\n  top_k: 5\n'
        'confidence:\n  min_top_score: 0.01\n  min_supporting_chunks: 1\n',
        encoding='utf-8',
    )

    return AppSettings(
        index_dir=index_dir,
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        models_config=Path('configs/models.yaml'),
        retrieval_config=retrieval_cfg,
    )


def test_api_health_configs_search_and_refusal(tmp_path: Path) -> None:
    settings = _setup_workspace(tmp_path)
    client = TestClient(create_app(settings))

    health = client.get('/health')
    assert health.status_code == 200
    assert health.json()['bm25_ready'] is True
    assert health.json()['manifest_document_count'] == 1

    configs = client.get('/configs')
    assert configs.status_code == 200
    assert 'bge-m3' in configs.json()['embedding_models']

    ok_resp = client.post(
        '/search',
        json={'query': 'university admissions circular', 'mode': 'bm25', 'rerank': 'lexical'},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body['confidence']['sufficient'] is True
    assert body['refusal_message'] is None
    assert body['citations'][0]['title'] == 'UGC Admissions Handbook 2026'
    assert body['citations'][0]['label'] == '[1] UGC Admissions Handbook 2026 (p.1)'

    refuse_resp = client.post(
        '/search',
        json={'query': 'unrelated nonexistent marine biology', 'mode': 'bm25'},
    )
    assert refuse_resp.status_code == 200
    refused = refuse_resp.json()
    assert refused['confidence']['sufficient'] is False
    assert refused['citations'] == []
    assert refused['refusal_message'] == INSUFFICIENT_EVIDENCE_MESSAGE


def test_api_and_service_pdf_page_preview(tmp_path: Path) -> None:
    settings = _setup_workspace(tmp_path)
    png = render_pdf_page_png(settings.raw_dir, 'admissions.pdf', 1, dpi=100)
    assert png.startswith(b'\x89PNG')

    client = TestClient(create_app(settings))
    resp = client.get('/documents/ugc-2026/pages/1/preview')
    assert resp.status_code == 200
    assert resp.headers['content-type'] == 'image/png'
    assert resp.content.startswith(b'\x89PNG')

    assert client.get('/documents/ugc-2026/pages/99/preview').status_code == 400
    assert client.get('/documents/unknown-doc/pages/1/preview').status_code == 404


def test_streamlit_app_module_loads_and_formats_summary() -> None:
    app_path = Path('app/streamlit_app.py')
    spec = importlib.util.spec_from_file_location('lankadocs_streamlit_app', app_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    summary = module.build_evidence_summary(
        {
            'results': [
                {
                    'citation': {'label': '[1] UGC Handbook (p.1)'},
                    'chunk': {'text': 'Admission eligibility rules for 2026.'},
                }
            ]
        }
    )
    assert '[1] UGC Handbook (p.1): Admission eligibility rules for 2026.' == summary
