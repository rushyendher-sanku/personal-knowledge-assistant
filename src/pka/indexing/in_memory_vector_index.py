from threading import Lock

import numpy as np

from pka.models.chunk import Chunk
from pka.models.embedding_metadata import EmbeddingMetadata


class InMemoryVectorIndex:
    """Store an append-only embedding matrix aligned with the original chunks."""

    def __init__(self, embedding_metadata: EmbeddingMetadata) -> None:
        self._embedding_metadata = embedding_metadata
        self._rows: tuple[list[Chunk], np.ndarray] = (
            [],
            np.empty((0, embedding_metadata.dimension), dtype=np.float32),
        )
        self._write_lock = Lock()

    @property
    def embedding_metadata(self) -> EmbeddingMetadata:
        return self._embedding_metadata

    @property
    def embeddings(self) -> np.ndarray:
        """Return a copy of the matrix in chunk insertion order."""
        _, matrix = self._rows
        return matrix.copy()

    @property
    def size(self) -> int:
        chunks, _ = self._rows
        return len(chunks)

    def get_chunk(self, index: int) -> Chunk:
        """Return the original chunk corresponding to an embedding row."""
        chunks, _ = self._rows
        return chunks[index]

    def add(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        *,
        embedding_metadata: EmbeddingMetadata,
    ) -> None:
        """Append a fully validated batch with its generating provider's metadata."""
        metadata = self.embedding_metadata
        if embedding_metadata != metadata:
            raise ValueError("Batch embedding metadata is incompatible with this index.")
        if not isinstance(embeddings, np.ndarray) or embeddings.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional NumPy array.")

        batch = chunks.copy()
        if embeddings.shape[0] != len(batch):
            raise ValueError("Chunk count must match the number of embedding rows.")
        if embeddings.shape[1] != metadata.dimension:
            raise ValueError("Embedding dimension does not match this index.")
        if embeddings.dtype.kind not in "fiu":
            raise ValueError("Embeddings must contain real numbers.")
        if not batch:
            return

        with np.errstate(over="ignore", under="ignore"):
            vectors = np.array(embeddings, dtype=np.float32, order="C", copy=True)
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must be finite in float32.")

        # Compute the norms at higher precision to avoid float32 overflow or underflow.
        norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
        if np.any(norms == 0):
            raise ValueError("Embeddings must have nonzero magnitude.")
        if metadata.normalize_embeddings and not np.allclose(norms, 1.0, rtol=1e-5, atol=1e-6):
            raise ValueError("Embeddings must have unit magnitude for this index.")

        batch_ids = {chunk.chunk_id for chunk in batch}
        with self._write_lock:
            stored_chunks, matrix = self._rows
            if len(batch_ids) != len(batch) or not batch_ids.isdisjoint(
                chunk.chunk_id for chunk in stored_chunks
            ):
                raise ValueError("Duplicate chunk IDs are not allowed.")

            self._rows = stored_chunks + batch, np.concatenate((matrix, vectors))
