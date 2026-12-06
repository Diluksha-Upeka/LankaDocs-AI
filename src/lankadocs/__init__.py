'''LankaDocs AI ingestion package.'''

from .core import (
    ChunkRecord,
    PageRecord,
    chunk_page,
    detect_language,
    looks_usable,
    normalize_text,
)
from .ingestion import extract_pdf, file_sha256, ingest, load_manifest

__version__ = '0.1.0'

__all__ = [
    'ChunkRecord',
    'PageRecord',
    '__version__',
    'chunk_page',
    'detect_language',
    'extract_pdf',
    'file_sha256',
    'ingest',
    'load_manifest',
    'looks_usable',
    'normalize_text',
]
