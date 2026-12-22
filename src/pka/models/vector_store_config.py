from dataclasses import dataclass
from enum import Enum

from pka.models.embedding_metadata import EmbeddingMetadata


class DistanceMetric(Enum):
    COSINE = "cosine"


@dataclass(frozen=True)
class VectorStoreConfig:
    url: str
    collection_name: str
    distance_metric: DistanceMetric
    embedding_metadata: EmbeddingMetadata
    batch_size: int
    timeout_seconds: int = 5

    def __post_init__(self) -> None:
        if not self.collection_name.strip():
            raise ValueError("Vector store collection name must not be blank.")
        if self.timeout_seconds <= 0:
            raise ValueError("Vector store timeout must be positive.")
        if self.batch_size <= 0:
            raise ValueError("Vector store batch size must be positive.")
        if not isinstance(self.distance_metric, DistanceMetric):
            raise ValueError("Unsupported vector store distance metric.")
