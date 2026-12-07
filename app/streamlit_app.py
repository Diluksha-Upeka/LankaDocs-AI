from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lankadocs.api.service import (  # noqa: E402
    execute_search_with_citations,
    get_runtime_metadata,
    render_pdf_page_png,
)

SAMPLE_QUERIES = {
    'English': 'university admission circular rules',
    'Sinhala (සිංහල)': 'ශ්‍රී ලංකා විශ්වවිද්‍යාල ප්‍රවේශ අත්පොත',
    'Tamil (தமிழ்)': 'இலங்கை பல்கலைக்கழக அனுமதி அறிவித்தல்',
}


def build_evidence_summary(payload: dict[str, Any]) -> str:
    """Format a concise extractive summary from top retrieved passages before Milestone 3 LLM synthesis."""
    results = payload.get('results') or []
    if not results:
        return payload.get('refusal_message') or 'No matching passages found.'
    lines = []
    for item in results[:3]:
        cit = item['citation']
        snippet = item['chunk']['text'].strip().replace('\n', ' ')
        if len(snippet) > 260:
            snippet = snippet[:257].rstrip() + '...'
        lines.append(f"{cit['label']}: {snippet}")
    return '\n\n'.join(lines)


def _run_remote_search(api_url: str, params: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=60.0) as client:
        response = client.post(f"{api_url.rstrip('/')}/search", json=params)
        response.raise_for_status()
        return response.json()


def _fetch_remote_preview(api_url: str, document_id: str, page_number: int) -> bytes | None:
    with httpx.Client(timeout=30.0) as client:
        response = client.get(
            f"{api_url.rstrip('/')}/documents/{document_id}/pages/{page_number}/preview"
        )
        if response.status_code == 200:
            return response.content
    return None


def main() -> None:
    st.set_page_config(page_title='LankaDocs AI', page_icon='📄', layout='wide')
    st.title('LankaDocs AI — Multilingual Sri Lankan Document Search')
    st.caption('Sinhala (si) · Tamil (ta) · English (en) | Hybrid BM25 + Dense Retrieval & Citations')

    default_index_dir = ROOT_DIR / 'data' / 'indexes'
    default_raw_dir = ROOT_DIR / 'data' / 'raw'
    default_manifest = ROOT_DIR / 'data' / 'manifests' / 'documents.csv'
    default_models_cfg = ROOT_DIR / 'configs' / 'models.yaml'
    default_retrieval_cfg = ROOT_DIR / 'configs' / 'retrieval.yaml'

    meta = get_runtime_metadata(
        models_config=default_models_cfg,
        retrieval_config=default_retrieval_cfg,
        index_dir=default_index_dir,
        manifest_path=default_manifest,
    )
    available_models = list((meta.get('embedding_models') or {}).keys()) or ['bge-m3']

    with st.sidebar:
        st.header('Experiment Configuration')
        ui_mode = st.radio(
            'Interface Mode',
            ['Grounded Evidence View', 'Search-Only Inspection'],
            index=0,
        )
        retrieval_mode = st.selectbox('Retrieval Mode', ['hybrid', 'bm25', 'dense'], index=0)
        default_model_idx = (
            available_models.index(meta['default_embedding_model'])
            if meta.get('default_embedding_model') in available_models
            else 0
        )
        model_key = st.selectbox(
            'Embedding Model',
            available_models,
            index=default_model_idx,
            disabled=(retrieval_mode == 'bm25'),
        )
        backend = st.selectbox(
            'Vector Backend',
            ['local', 'qdrant'],
            index=0,
            disabled=(retrieval_mode == 'bm25'),
        )
        rerank = st.selectbox('Reranker', ['none', 'lexical', 'cross-encoder'], index=0)
        top_k = st.slider('Top-K Passages', min_value=1, max_value=15, value=5)
        answer_language = st.selectbox(
            'Preferred Answer Language',
            ['auto', 'en', 'si', 'ta'],
            index=0,
        )

        st.divider()
        st.subheader('Index & Runtime Paths')
        api_url = st.text_input('Optional FastAPI URL (leave blank for local mode)', value='')
        index_dir = Path(st.text_input('Index Directory', value=str(default_index_dir)))
        raw_dir = Path(st.text_input('Raw PDF Directory', value=str(default_raw_dir)))
        manifest_path = Path(st.text_input('Manifest CSV', value=str(default_manifest)))

        st.divider()
        st.caption(
            f"BM25 Ready: `{meta['bm25_ready']}` | "
            f"Dense Ready: `{meta['dense_models_ready'] or 'none'}` | "
            f"Manifest Docs: `{meta['manifest_document_count']}`"
        )

    st.write('Sample queries:')
    sample_cols = st.columns(len(SAMPLE_QUERIES))
    for col, (label, sample_text) in zip(sample_cols, SAMPLE_QUERIES.items(), strict=False):
        if col.button(label, use_container_width=True):
            st.session_state['query_input'] = sample_text

    query = st.text_area(
        'Enter your query in Sinhala, Tamil, or English',
        key='query_input',
        height=90,
        placeholder='Ask a question or enter keywords in සිංහල, தமிழ், or English...',
    )
    run_clicked = st.button('Search Documents', type='primary')

    if run_clicked and query.strip():
        try:
            if api_url.strip():
                payload = _run_remote_search(
                    api_url.strip(),
                    {
                        'query': query.strip(),
                        'mode': retrieval_mode,
                        'model_key': None if retrieval_mode == 'bm25' else model_key,
                        'backend': backend,
                        'rerank': rerank,
                        'top_k': top_k,
                        'answer_language': answer_language,
                    },
                )
            else:
                payload = execute_search_with_citations(
                    query=query.strip(),
                    index_dir=index_dir,
                    models_config=default_models_cfg,
                    retrieval_config=default_retrieval_cfg,
                    manifest_path=manifest_path,
                    model_key=None if retrieval_mode == 'bm25' else model_key,
                    mode=retrieval_mode,
                    top_k=top_k,
                    backend=backend,
                    rerank=rerank,
                    answer_language=answer_language,
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f'Search failed: {exc}')
            return

        st.info(f"Experiment Config: `{payload['experiment_id']}` | Answer Language: `{answer_language}`")
        conf = payload['confidence']
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Sufficient Evidence', 'Yes' if conf['sufficient'] else 'No')
        m2.metric('Top Score', f"{conf['top_score']:.4f}")
        m3.metric('Supporting Chunks', str(conf['supporting_chunks']))
        m4.metric('Distinct Pages', str(conf['distinct_pages']))

        if ui_mode == 'Grounded Evidence View':
            if conf['sufficient']:
                st.subheader('Grounded Supporting Evidence')
                st.markdown(build_evidence_summary(payload))
                st.subheader('Numbered Citations')
                for cit in payload['citations']:
                    url_part = f" — [Source]({cit['source_url']})" if cit.get('source_url') else ''
                    st.markdown(
                        f"- **{cit['label']}** · `{cit['document_id']}` · "
                        f"lang=`{cit['language']}` · method=`{cit['extraction_method']}`{url_part}"
                    )
            else:
                st.warning(payload['refusal_message'])
                st.caption(f"Policy detail: {conf['reason']}")

        heading = (
            'Retrieved Passages'
            if (ui_mode == 'Search-Only Inspection' or conf['sufficient'])
            else 'Potentially Relevant Candidates (Below Threshold)'
        )
        st.subheader(heading)

        results = payload.get('results') or []
        if not results:
            st.write('No candidate chunks matched the query.')
        for item in results:
            chunk = item['chunk']
            cit = item['citation']
            header = (
                f"#{item['rank']} [{item['score']:.4f}] {cit['title']} — "
                f"Page {chunk['page_number']} ({chunk['language']}, {chunk['extraction_method']})"
            )
            with st.expander(header, expanded=(item['rank'] == 1)):
                st.write(chunk['text'])
                st.caption(
                    f"chunk_id=`{chunk['chunk_id']}` | doc=`{chunk['document_id']}` | "
                    f"chars={chunk['start_character']}..{chunk['end_character']} | "
                    f"components={item.get('component_scores')}"
                )
                preview_key = f"preview_{chunk['chunk_id']}"
                if st.checkbox('Show cited PDF page preview', key=preview_key):
                    try:
                        if api_url.strip():
                            png = _fetch_remote_preview(
                                api_url.strip(), chunk['document_id'], int(chunk['page_number'])
                            )
                        else:
                            png = render_pdf_page_png(
                                raw_dir=raw_dir,
                                source_file=chunk['source_file'],
                                page_number=int(chunk['page_number']),
                            )
                        if png:
                            st.image(
                                png,
                                caption=f"{cit['title']} — Page {chunk['page_number']}",
                                use_container_width=True,
                            )
                        else:
                            st.info('Source PDF preview is unavailable for this document.')
                    except FileNotFoundError:
                        st.info(f"Raw PDF not found in `{raw_dir}` for `{chunk['source_file']}`.")
                    except Exception as exc:  # noqa: BLE001
                        st.warning(f'Could not render page preview: {exc}')
    elif run_clicked:
        st.warning('Enter a query in Sinhala, Tamil, or English before searching.')


if __name__ == '__main__':
    main()
