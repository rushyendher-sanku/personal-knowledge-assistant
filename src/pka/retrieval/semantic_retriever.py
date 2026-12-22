from pka.embeddings.embedding_provider import EmbeddingProvider
from pka.models.retrieved_chunk import RetrievedChunk
from pka.vector_store.base_vector_store import BaseVectorStore


class SemanticRetriever:
    """Embed a text query and retrieve matches from the configured vector store."""

    def __init__(
        self, embedding_provider: EmbeddingProvider, vector_store: BaseVectorStore
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return up to top_k matches in the vector store's result order."""
        if not query.strip():
            raise ValueError("Query must contain non-whitespace text.")

        vector = self.embedding_provider.embed_query(query)
        return self.vector_store.query(
            embedding=vector,
            top_k=top_k,
            embedding_metadata=self.embedding_provider.embedding_metadata
        )
