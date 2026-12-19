from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    revision: str | None = None
    device: str = "cpu"
    batch_size: int = 32
    normalize_embeddings: bool = True
    query_prefix: str = ""
    document_prefix: str = ""

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("Embedding batch size must be positive.")
