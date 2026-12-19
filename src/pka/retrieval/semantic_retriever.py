from operator import index

import numpy as np

from pka.embeddings.embedding_provider import EmbeddingProvider
from pka.indexing.in_memory_vector_index import InMemoryVectorIndex
from pka.models.retrieved_chunk import RetrievedChunk


class SemanticRetriever:
    """Rank indexed chunks by exact cosine similarity using unit embeddings."""

    def __init__(
        self, embedding_provider: EmbeddingProvider, vector_index: InMemoryVectorIndex
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_index = vector_index

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return up to top_k matches, breaking ties by index insertion order."""
        if not query.strip():
            raise ValueError("Query must contain non-whitespace text.")
        top_k = index(top_k)
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        metadata = self.vector_index.embedding_metadata
        if self.embedding_provider.embedding_metadata != metadata:
            raise ValueError("Embedding provider is incompatible with the vector index.")
        if not metadata.normalize_embeddings:
            raise ValueError("Semantic retrieval requires normalized embeddings.")

        documents = self.vector_index.embeddings
        if not len(documents):
            return []

        vector = self.embedding_provider.embed_query(query)
        if not isinstance(vector, np.ndarray) or vector.shape != (metadata.dimension,):
            raise ValueError(f"Query embedding must have shape ({metadata.dimension},).")
        if vector.dtype.kind not in "fiu" or not np.isfinite(vector).all():
            raise ValueError("Query embedding must contain finite real values.")
        norm = np.linalg.norm(vector.astype(np.float64))
        if norm == 0:
            raise ValueError("Query embedding must have nonzero magnitude.")
        if not np.isclose(norm, 1.0, rtol=1e-5, atol=1e-6):
            raise ValueError("Query embedding must have unit magnitude.")

        scores = documents @ vector
        rows = np.argsort(-scores, kind="stable")[:top_k]
        return [
            RetrievedChunk(
                chunk=self.vector_index.get_chunk(int(row)),
                score=float(scores[row]),
                rank=rank,
            )
            for rank, row in enumerate(rows, start=1)
        ]
