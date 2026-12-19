from abc import ABC, abstractmethod

import numpy as np

from pka.models.embedding_config import EmbeddingConfig
from pka.models.embedding_metadata import EmbeddingMetadata


class EmbeddingProvider(ABC):
    embedding_config: EmbeddingConfig

    @property
    def embedding_metadata(self) -> EmbeddingMetadata:
        """Return the compatibility metadata for vectors from this provider."""
        config = self.embedding_config
        return EmbeddingMetadata(
            model_name=config.model_name,
            revision=config.revision or None,
            dimension=self.get_embedding_dimension(),
            normalize_embeddings=config.normalize_embeddings,
            query_prefix=config.query_prefix,
            document_prefix=config.document_prefix,
        )

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Encode one query as a vector of shape (dimension,)."""

    @abstractmethod
    def embed_documents(self, documents: list[str]) -> np.ndarray:
        """Encode documents in input order as an array of shape (count, dimension)."""

    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """Return the number of values in each embedding."""

    @abstractmethod
    def get_provider_max_chunk_size(self) -> int | None:
        """Return the full input token limit, including prefix and special tokens."""
