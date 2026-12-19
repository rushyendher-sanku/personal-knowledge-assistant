from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingMetadata:
    """Identify the configured model and encoding settings for a vector space."""

    model_name: str
    dimension: int
    revision: str | None = None
    normalize_embeddings: bool = True
    query_prefix: str = ""
    document_prefix: str = ""

    def __post_init__(self) -> None:
        if self.dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")
