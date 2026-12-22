from abc import ABC, abstractmethod

import numpy as np

from pka.models.chunk import Chunk
from pka.models.embedding_metadata import EmbeddingMetadata
from pka.models.retrieval_filter import RetrievalFilter
from pka.models.retrieved_chunk import RetrievedChunk


class BaseVectorStore(ABC):

    @abstractmethod
    def initialize(self) -> None:
        ...

    @property
    def embedding_metadata(self) -> EmbeddingMetadata:
        ...

    @abstractmethod
    def upsert(
            self,
            chunks: list[Chunk],
            embeddings: np.ndarray,
            *,
            top_k: int,
            embedding_metadata: EmbeddingMetadata,
            score_threshold: float | None = None,
            filters: RetrievalFilter | None = None
    ) -> None:
        ...

    @abstractmethod
    def query(
        self,
        embedding: np.ndarray,
        *,
        top_k: int,
        embedding_metadata: EmbeddingMetadata,
    ) -> list[RetrievedChunk]:
        ...

    @abstractmethod
    def delete_by_chunk_ids(
            self,
            chunk_ids: list[str],
    ) -> None:
        ...

    @abstractmethod
    def delete_by_document_id(
            self,
            document_id: str,
    ) -> None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...