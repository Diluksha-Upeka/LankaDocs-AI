from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
import yaml

from ..core import ChunkRecord, ScoredChunk
from .sparse import load_chunks, save_chunks


@dataclass(frozen=True, slots=True)
class EmbeddingModelConfig:
    """Configuration for a dense embedding model."""

    key: str
    model_name: str
    purpose: str = ''
    query_prefix: str = ''
    passage_prefix: str = ''
    normalize_embeddings: bool = True
    batch_size: int = 32


def load_model_configs(path: Path) -> dict[str, Any]:
    """Load embedding and reranker definitions from a YAML config file."""
    if not path.is_file():
        raise FileNotFoundError(f'Model config not found: {path}')
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    raw_models = raw.get('embedding_models') or {}
    if not isinstance(raw_models, dict) or not raw_models:
        raise ValueError('Model config must define a non-empty embedding_models mapping')

    models: dict[str, EmbeddingModelConfig] = {}
    for key, spec in raw_models.items():
        if not isinstance(spec, dict) or not spec.get('model_name'):
            raise ValueError(f'Embedding model "{key}" must specify model_name')
        models[key] = EmbeddingModelConfig(
            key=key,
            model_name=str(spec['model_name']),
            purpose=str(spec.get('purpose', '')),
            query_prefix=str(spec.get('query_prefix', '')),
            passage_prefix=str(spec.get('passage_prefix', '')),
            normalize_embeddings=bool(spec.get('normalize_embeddings', True)),
            batch_size=int(spec.get('batch_size', 32)),
        )

    return {
        'default_embedding_model': raw.get('default_embedding_model', next(iter(models))),
        'default_reranker': raw.get('default_reranker'),
        'embedding_models': models,
        'rerankers': raw.get('rerankers') or {},
    }


def get_model_config(path: Path, model_key: str | None = None) -> EmbeddingModelConfig:
    """Resolve a single EmbeddingModelConfig by key or default."""
    loaded = load_model_configs(path)
    key = model_key or loaded['default_embedding_model']
    models: dict[str, EmbeddingModelConfig] = loaded['embedding_models']
    if key not in models:
        available = ', '.join(sorted(models))
        raise ValueError(f'Unknown embedding model "{key}". Available: {available}')
    return models[key]


class Embedder(Protocol):
    """Protocol for dense query and passage embedding models."""

    @property
    def model_id(self) -> str: ...

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray: ...

    def encode_passages(self, passages: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Lazy-loading SentenceTransformer embedder supporting query/passage prefixes."""

    def __init__(self, config: EmbeddingModelConfig, device: str | None = None) -> None:
        self.config = config
        self.device = device
        self._model: Any = None

    @property
    def model_id(self) -> str:
        return self.config.key

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.config.model_name, device=self.device)
        return self._model

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        prefixed = [f'{prefix}{text}' if prefix else text for text in texts]
        vectors = self._get_model().encode(
            prefixed,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode(queries, self.config.query_prefix)

    def encode_passages(self, passages: Sequence[str]) -> np.ndarray:
        return self._encode(passages, self.config.passage_prefix)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return arr / safe_norms


class DenseIndex:
    """Dense vector index supporting local NumPy storage and Qdrant local/memory storage."""

    def __init__(
        self,
        chunks: Sequence[ChunkRecord],
        vectors: np.ndarray,
        model_id: str,
        backend: str = 'local',
        qdrant_path: Path | None = None,
        collection_name: str = 'lankadocs_chunks',
    ) -> None:
        if backend not in {'local', 'qdrant'}:
            raise ValueError(f'Unsupported vector backend: {backend}')
        self.chunks = list(chunks)
        self.vectors = _normalize_rows(vectors)
        self.model_id = model_id
        self.backend = backend
        self.collection_name = collection_name
        self._qdrant_path = qdrant_path
        self._client: Any = None
        if self.backend == 'qdrant':
            self._init_qdrant(qdrant_path)

    def _init_qdrant(self, qdrant_path: Path | None) -> None:
        from qdrant_client import QdrantClient, models

        location = str(qdrant_path) if qdrant_path is not None else ':memory:'
        self._client = QdrantClient(location) if qdrant_path is None else QdrantClient(path=location)
        if self.vectors.size == 0:
            return
        dim = int(self.vectors.shape[1])
        if self._client.collection_exists(self.collection_name):
            self._client.delete_collection(self.collection_name)
        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        points = [
            models.PointStruct(
                id=idx,
                vector=self.vectors[idx].tolist(),
                payload=self.chunks[idx].to_dict(),
            )
            for idx in range(len(self.chunks))
        ]
        if points:
            self._client.upsert(collection_name=self.collection_name, points=points)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> DenseIndex:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[ChunkRecord],
        embedder: Embedder,
        backend: str = 'local',
        qdrant_path: Path | None = None,
        collection_name: str = 'lankadocs_chunks',
    ) -> DenseIndex:
        """Encode chunks with an Embedder and construct a DenseIndex."""
        chunk_list = list(chunks)
        if not chunk_list:
            vectors = np.empty((0, 0), dtype=np.float32)
        else:
            vectors = embedder.encode_passages([chunk.text for chunk in chunk_list])
        return cls(
            chunks=chunk_list,
            vectors=vectors,
            model_id=embedder.model_id,
            backend=backend,
            qdrant_path=qdrant_path,
            collection_name=collection_name,
        )

    def search(self, query: str, embedder: Embedder, top_k: int = 5) -> list[ScoredChunk]:
        """Search the dense index for top-k chunks most similar to query."""
        if top_k <= 0 or not self.chunks or self.vectors.size == 0:
            return []
        query_vec = _normalize_rows(embedder.encode_queries([query]))
        if query_vec.size == 0:
            return []

        if self.backend == 'qdrant':
            if self._client is None:
                raise RuntimeError('Qdrant client is closed')
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=query_vec[0].tolist(),
                limit=min(top_k, len(self.chunks)),
            )
            results: list[ScoredChunk] = []
            for rank, point in enumerate(response.points, 1):
                chunk = self.chunks[int(point.id)]
                score = float(point.score)
                results.append(
                    ScoredChunk(
                        chunk=chunk,
                        score=score,
                        rank=rank,
                        method='dense',
                        component_scores={f'dense:{self.model_id}': score},
                        component_ranks={f'dense:{self.model_id}': rank},
                    )
                )
            return results

        scores = self.vectors @ query_vec[0]
        order = np.argsort(-scores, kind='stable')[:top_k]
        results = []
        for rank, idx in enumerate(order, 1):
            score = float(scores[idx])
            results.append(
                ScoredChunk(
                    chunk=self.chunks[int(idx)],
                    score=score,
                    rank=rank,
                    method='dense',
                    component_scores={f'dense:{self.model_id}': score},
                    component_ranks={f'dense:{self.model_id}': rank},
                )
            )
        return results

    def save(self, directory: Path) -> None:
        """Persist chunks, vectors, and metadata to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        save_chunks(directory / 'chunks.jsonl', self.chunks)
        vec_tmp = directory / 'vectors.npy.tmp'
        with vec_tmp.open('wb') as handle:
            np.save(handle, self.vectors)
        vec_tmp.replace(directory / 'vectors.npy')
        meta = {
            'index_type': 'dense',
            'model_id': self.model_id,
            'backend': self.backend,
            'collection_name': self.collection_name,
            'chunk_count': len(self.chunks),
            'dimension': int(self.vectors.shape[1]) if self.vectors.ndim == 2 and self.vectors.size else 0,
        }
        meta_tmp = directory / 'dense.json.tmp'
        meta_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        meta_tmp.replace(directory / 'dense.json')

    @classmethod
    def load(cls, directory: Path, backend: str | None = None) -> DenseIndex:
        """Load a saved DenseIndex from disk."""
        meta_path = directory / 'dense.json'
        if not meta_path.is_file():
            raise FileNotFoundError(f'Dense metadata not found: {meta_path}')
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        chunks = load_chunks(directory / 'chunks.jsonl')
        vectors = np.load(directory / 'vectors.npy')
        resolved_backend = backend or str(meta.get('backend', 'local'))
        qdrant_path = directory / 'qdrant' if resolved_backend == 'qdrant' else None
        return cls(
            chunks=chunks,
            vectors=vectors,
            model_id=str(meta['model_id']),
            backend=resolved_backend,
            qdrant_path=qdrant_path,
            collection_name=str(meta.get('collection_name', 'lankadocs_chunks')),
        )
