import numpy as np
from sentence_transformers import SentenceTransformer

from pka.embeddings.embedding_provider import EmbeddingProvider
from pka.models.embedding_config import EmbeddingConfig


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Encode text using a single Sentence Transformers model per instance."""

    def __init__(self, embedding_config: EmbeddingConfig) -> None:
        self.embedding_config = embedding_config
        self.model = SentenceTransformer(
            model_name_or_path=embedding_config.model_name,
            device=embedding_config.device or "cpu",
            revision=embedding_config.revision or None,
        )
        dimension = self.model.get_embedding_dimension()
        if dimension is None:
            raise ValueError(f"Model {embedding_config.model_name!r} has no embedding dimension.")
        self._embedding_dimension = dimension

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed([query], self.embedding_config.query_prefix, "Query")[0]

    def embed_documents(self, documents: list[str]) -> np.ndarray:
        if not documents:
            return np.empty((0, self.get_embedding_dimension()), dtype=np.float32)
        return self._embed(documents, self.embedding_config.document_prefix, "Document")

    def get_embedding_dimension(self) -> int:
        return self._embedding_dimension

    def get_provider_max_chunk_size(self) -> int | None:
        return self.model.max_seq_length

    def _embed(self, texts: list[str], prefix: str, input_kind: str) -> np.ndarray:
        for position, text in enumerate(texts, start=1):
            if not text.strip():
                raise ValueError(f"{input_kind} {position} must contain non-whitespace text.")

        limit = self.get_provider_max_chunk_size()

        if limit is not None:
            token_ids = self.model.preprocess(
                texts,
                prompt=prefix,
                processing_kwargs={
                    "common": {"return_tensors": None},
                    "text": {"truncation": False, "padding": False, "verbose": False},
                },
            )["input_ids"]
            for position, ids in enumerate(token_ids, start=1):
                if len(ids) > limit:
                    raise ValueError(
                        f"{input_kind} {position} has {len(ids)} tokens, exceeding "
                        f"the model's limit of {limit} (including prefix and special tokens)."
                    )

        embeddings = self.model.encode(
            texts,
            prompt=prefix,
            normalize_embeddings=self.embedding_config.normalize_embeddings,
            batch_size=self.embedding_config.batch_size,
            convert_to_numpy=True,
        )
        if not isinstance(embeddings, np.ndarray):
            raise TypeError("SentenceTransformer.encode() did not return a NumPy array.")
        return embeddings
