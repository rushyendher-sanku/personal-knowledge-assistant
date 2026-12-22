import numpy as np


def validate_cosine_embeddings(
    embeddings: np.ndarray,
    chunk_count: int,
    dimension: int,
) -> np.ndarray:
    """Validate a complete cosine batch and return a float32 copy in row order."""
    if not isinstance(embeddings, np.ndarray) or embeddings.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional NumPy array.")
    if embeddings.shape[0] != chunk_count:
        raise ValueError("Chunk count must match the number of embedding rows.")
    if embeddings.shape[1] != dimension:
        raise ValueError("Embedding dimension does not match the expected dimension.")
    if embeddings.dtype.kind not in "fiu":
        raise ValueError("Embeddings must contain real numbers.")

    with np.errstate(over="ignore", under="ignore"):
        vectors = np.array(embeddings, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be finite in float32.")
    if not np.any(vectors, axis=1).all():
        raise ValueError("Embeddings must have nonzero magnitude.")
    return vectors
