'''LankaDocs AI ingestion package.'''

from .core import (
    ChunkRecord,
    PageRecord,
    ScoredChunk,
    chunk_page,
    detect_language,
    looks_usable,
    normalize_text,
)
from .indexing import (
    BM25Index,
    DenseIndex,
    Embedder,
    EmbeddingModelConfig,
    SentenceTransformerEmbedder,
    get_model_config,
    load_chunks,
    load_model_configs,
    tokenize_multilingual,
)
from .ingestion import extract_pdf, file_sha256, ingest, load_manifest
from .retrieval import (
    ConfidenceAssessment,
    ConfidencePolicy,
    CrossEncoderReranker,
    HybridRetriever,
    LexicalOverlapReranker,
    Reranker,
    assess_evidence,
    reciprocal_rank_fusion,
)

__version__ = '0.1.0'

__all__ = [
    'BM25Index',
    'ChunkRecord',
    'ConfidenceAssessment',
    'ConfidencePolicy',
    'CrossEncoderReranker',
    'DenseIndex',
    'Embedder',
    'EmbeddingModelConfig',
    'HybridRetriever',
    'LexicalOverlapReranker',
    'PageRecord',
    'Reranker',
    'ScoredChunk',
    'SentenceTransformerEmbedder',
    '__version__',
    'assess_evidence',
    'chunk_page',
    'detect_language',
    'extract_pdf',
    'file_sha256',
    'get_model_config',
    'ingest',
    'load_chunks',
    'load_manifest',
    'load_model_configs',
    'looks_usable',
    'normalize_text',
    'reciprocal_rank_fusion',
    'tokenize_multilingual',
]
