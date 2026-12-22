from collections.abc import Iterable
from dataclasses import asdict
from http import HTTPStatus
from itertools import batched
from uuid import UUID, uuid5

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from pka.indexing.embedding_validation import validate_cosine_embeddings
from pka.models.chunk import Chunk
from pka.models.embedding_metadata import EmbeddingMetadata
from pka.models.retrieval_filter import RetrievalFilter
from pka.models.retrieved_chunk import RetrievedChunk
from pka.models.vector_store_config import DistanceMetric, VectorStoreConfig
from pka.vector_store.base_vector_store import BaseVectorStore

_QDRANT_DISTANCES = {DistanceMetric.COSINE: models.Distance.COSINE}
_EMBEDDING_METADATA_KEY = "embedding_metadata"
# Keep this namespace stable so existing points retain their IDs.
_POINT_ID_NAMESPACE = UUID("65297890-cf39-4143-9fc1-cca62d8750eb")


class QdrantVectorStore(BaseVectorStore):

    def __init__(
        self,
        vector_store_config: VectorStoreConfig,
        *,
        client: QdrantClient | None = None,
        query_chunk_ids: Iterable[str] | None = None,
    ) -> None:
        """Optionally restrict queries to the supplied chunk IDs."""
        self.vector_store_config = vector_store_config
        self._initialized = False
        self._query_filter = None
        if query_chunk_ids is not None:
            point_ids: list[models.ExtendedPointId] = []
            point_ids.extend(self._point_id(chunk_id) for chunk_id in query_chunk_ids)
            self._query_filter = models.Filter(must=models.HasIdCondition(has_id=point_ids))
        self._owns_client = client is None
        if client is None:
            client = QdrantClient(
                url=vector_store_config.url,
                timeout=vector_store_config.timeout_seconds,
            )
        self.client = client

    @property
    def embedding_metadata(self) -> EmbeddingMetadata:
        return self.vector_store_config.embedding_metadata

    def initialize(self) -> None:
        self._initialized = False
        config = self.vector_store_config
        collection_name = config.collection_name
        dimension = self.embedding_metadata.dimension
        distance = _QDRANT_DISTANCES[config.distance_metric]
        expected_metadata = asdict(self.embedding_metadata)

        if not self.client.collection_exists(collection_name):
            try:
                self.client.create_collection(
                    collection_name,
                    vectors_config=models.VectorParams(size=dimension, distance=distance),
                    metadata={_EMBEDDING_METADATA_KEY: expected_metadata},
                )
            except UnexpectedResponse as error:
                # Another initializer may have created the collection since the existence check.
                if error.status_code not in (HTTPStatus.BAD_REQUEST, HTTPStatus.CONFLICT):
                    raise
                if not self.client.collection_exists(collection_name):
                    raise

        collection_config = self.client.get_collection(collection_name).config
        vectors = collection_config.params.vectors
        if not isinstance(vectors, models.VectorParams) or vectors.multivector_config is not None:
            raise ValueError(f"Qdrant collection {collection_name!r} must use one unnamed dense vector.")
        if vectors.size != dimension:
            raise ValueError(
                f"Qdrant collection {collection_name!r} has vector dimension {vectors.size}, "
                f"expected {dimension}."
            )
        if vectors.distance != distance:
            raise ValueError(
                f"Qdrant collection {collection_name!r} uses distance {vectors.distance.value}, "
                f"expected {distance.value}."
            )

        stored_metadata = (collection_config.metadata or {}).get(_EMBEDDING_METADATA_KEY)
        if stored_metadata != expected_metadata:
            raise ValueError(
                f"Qdrant collection {collection_name!r} has missing or incompatible embedding metadata."
            )
        self._initialized = True

    def _require_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError("Call QdrantVectorStore.initialize() successfully before using the store.")

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid5(_POINT_ID_NAMESPACE, chunk_id))

    def _validate_embedding_metadata(self, embedding_metadata: EmbeddingMetadata) -> None:
        if embedding_metadata != self.embedding_metadata:
            raise ValueError("Batch embedding metadata is incompatible with this vector store.")

    @staticmethod
    def _validate_chunks(chunks: list[Chunk]) -> None:
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk IDs are not allowed.")

    def upsert(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        *,
        embedding_metadata: EmbeddingMetadata,
    ) -> None:
        self._require_initialized()
        self._validate_embedding_metadata(embedding_metadata)
        vectors = validate_cosine_embeddings(embeddings, len(chunks), self.embedding_metadata.dimension)
        self._validate_chunks(chunks)

        config = self.vector_store_config
        for batch in batched(zip(chunks, vectors, strict=True), config.batch_size):
            points = [
                models.PointStruct(
                    id=self._point_id(chunk.chunk_id),
                    vector=vector.tolist(),
                    payload=chunk.model_dump(mode="json", exclude_computed_fields=True),
                )
                for chunk, vector in batch
            ]
            self.client.upsert(collection_name=config.collection_name, points=points, wait=True)

    @staticmethod
    def _build_query_filter(filters: RetrievalFilter | None) -> models.Filter | None:
        if filters is None:
            return None

        conditions: list[models.Condition] = []
        for key, ids in (("document_id", filters.document_ids), ("chunk_id", filters.chunk_ids)):
            if ids is not None:
                conditions.append(models.FieldCondition(key=key, match=models.MatchAny(any=ids)))

        return models.Filter(must=conditions) if conditions else None

    def query(
        self,
        embedding: np.ndarray,
        *,
        top_k: int,
        embedding_metadata: EmbeddingMetadata,
        score_threshold: float | None = None,
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        self._require_initialized()
        self._validate_embedding_metadata(embedding_metadata)
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not isinstance(embedding, np.ndarray) or embedding.ndim != 1:
            raise ValueError("Query embedding must be a one-dimensional NumPy array.")

        vectors = validate_cosine_embeddings(
            embedding[np.newaxis, :], 1, self.embedding_metadata.dimension
        )
        query_filter = self._build_query_filter(filters)
        if query_filter is None:
            query_filter = self._query_filter
        elif self._query_filter is not None:
            query_filter = models.Filter(must=[self._query_filter, query_filter])

        response = self.client.query_points(
            collection_name=self.vector_store_config.collection_name,
            query=vectors[0].tolist(),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
            score_threshold=score_threshold,
        )

        return [
            RetrievedChunk(chunk=Chunk.model_validate(point.payload), score=point.score, rank=rank)
            for rank, point in enumerate(response.points, start=1)
        ]

    def delete_by_chunk_ids(self, chunk_ids: list[str]) -> None:
        self._require_initialized()
        if not chunk_ids:
            return
        if any(not chunk_id.strip() for chunk_id in chunk_ids):
            raise ValueError("Chunk IDs must contain non-whitespace characters.")

        point_ids: list[models.ExtendedPointId] = []
        point_ids.extend(self._point_id(chunk_id) for chunk_id in chunk_ids)
        self.client.delete(
            collection_name=self.vector_store_config.collection_name,
            points_selector=models.PointIdsList(points=point_ids),
            wait=True,
        )

    def delete_by_document_id(self, document_id: str) -> None:
        self._require_initialized()
        if not document_id.strip():
            raise ValueError("Document ID must contain non-whitespace characters.")

        document_filter = models.Filter(
            must=models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            )
        )
        self.client.delete(
            collection_name=self.vector_store_config.collection_name,
            points_selector=models.FilterSelector(filter=document_filter),
            wait=True
        )

    def close(self) -> None:
        self._initialized = False
        if self._owns_client:
            self.client.close()
