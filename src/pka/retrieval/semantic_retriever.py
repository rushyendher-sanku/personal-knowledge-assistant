from pka.embeddings.embedding_provider import EmbeddingProvider
from pka.models.retrieval_request import RetrievalRequest
from pka.models.retrieved_chunk import RetrievedChunk
from pka.vector_store.base_vector_store import BaseVectorStore


class SemanticRetriever:
    """Embed a text query and retrieve matches from the configured vector store."""

    def __init__(
        self, embedding_provider: EmbeddingProvider, vector_store: BaseVectorStore
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        """Return matches for the request in the vector store's result order."""
        vector = self.embedding_provider.embed_query(request.query)
        return self.vector_store.query(
            embedding=vector,
            top_k=request.top_k,
            embedding_metadata=self.embedding_provider.embedding_metadata,
            score_threshold=request.score_threshold,
            filters=request.filters,
        )
