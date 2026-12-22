from threading import Lock

import numpy as np

from pka.embeddings.embedding_provider import EmbeddingProvider
from pka.indexing.embedding_validation import validate_cosine_embeddings
from pka.models.chunk import Chunk
from pka.models.embedding_metadata import EmbeddingMetadata
from pka.models.retrieved_chunk import RetrievedChunk
from pka.vector_store.base_vector_store import BaseVectorStore


class InMemoryVectorStore(BaseVectorStore):
    """Store chunks by ID and rank them by exact cosine similarity."""

    def __init__(self, embedding_provider: EmbeddingProvider) -> None:
        self._embedding_metadata = embedding_provider.embedding_metadata
        self._entries: dict[str, tuple[Chunk, np.ndarray]] | None = None
        self._lock = Lock()

    @property
    def embedding_metadata(self) -> EmbeddingMetadata:
        return self._embedding_metadata

    def initialize(self) -> None:
        with self._lock:
            if self._entries is None:
                self._entries = {}

    def _require_entries(
        self, embedding_metadata: EmbeddingMetadata
    ) -> dict[str, tuple[Chunk, np.ndarray]]:
        entries = self._entries
        if entries is None:
            raise RuntimeError("Call InMemoryVectorStore.initialize() before using the store.")
        if embedding_metadata != self.embedding_metadata:
            raise ValueError("Embedding metadata is incompatible with this vector store.")
        return entries

    def upsert(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        *,
        embedding_metadata: EmbeddingMetadata,
    ) -> None:
        with self._lock:
            entries = self._require_entries(embedding_metadata)
            batch = chunks.copy()
            vectors = validate_cosine_embeddings(
                embeddings, len(batch), self.embedding_metadata.dimension
            )
            if len({chunk.chunk_id for chunk in batch}) != len(batch):
                raise ValueError("Duplicate chunk IDs are not allowed within an upsert batch.")

            # Float64 keeps the norms of finite float32 embeddings in range.
            vectors = vectors.astype(np.float64)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            updates = {
                chunk.chunk_id: (chunk, vector.copy())
                for chunk, vector in zip(batch, vectors, strict=True)
            }
            entries.update(updates)

    def query(
        self,
        embedding: np.ndarray,
        *,
        top_k: int,
        embedding_metadata: EmbeddingMetadata,
    ) -> list[RetrievedChunk]:
        with self._lock:
            entries = tuple(self._require_entries(embedding_metadata).values())

        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not isinstance(embedding, np.ndarray) or embedding.ndim != 1:
            raise ValueError("Query embedding must be a one-dimensional NumPy array.")
        vectors = validate_cosine_embeddings(
            embedding[np.newaxis, :], 1, self.embedding_metadata.dimension
        )
        if not entries:
            return []

        query = vectors[0].astype(np.float64)
        query /= np.linalg.norm(query)
        chunks, indexed_vectors = zip(*entries, strict=True)
        scores = np.clip(np.stack(indexed_vectors) @ query, -1.0, 1.0)
        rows = np.argsort(-scores, kind="stable")[:int(top_k)]
        return [
            RetrievedChunk(chunk=chunks[row], score=float(scores[row]), rank=rank)
            for rank, row in enumerate(rows, start=1)
        ]

    def delete_by_chunk_ids(self, chunk_ids: list[str]) -> None:
        pass

    def delete_by_document_id(self, document_id: str) -> None:
        pass

    def close(self) -> None:
        with self._lock:
            self._entries = None
