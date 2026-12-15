import json
from hashlib import sha256

from pka.models.chunk_config import ChunkConfig
from pka.models.source_span import SourceSpan


def config_version(config: ChunkConfig, *, algorithm_version: int) -> str:
    """Fingerprint the chunking settings and the strategy's algorithm version."""
    return _hash_json(
        {
            "strategy": config.strategy,
            "chunk_size": config.chunk_size,
            "overlap": config.overlap,
            "size_unit": config.size_unit,
            "algorithm_version": algorithm_version,
        }
    )


def chunk_id(
    document_id: str,
    content_hash: str,
    config_version: str,
    source_spans: list[SourceSpan],
) -> str:
    """Derive a stable ID from the source revision, settings, and ordered spans."""
    return _hash_json(
        {
            "document_id": document_id,
            "content_hash": content_hash,
            "config_version": config_version,
            "source_spans": [span.model_dump(mode="json") for span in source_spans],
        }
    )


def _hash_json(payload: dict[str, object]) -> str:
    """Return the SHA-256 digest of JSON serialized with stable key order and spacing."""
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(canonical_json.encode("utf-8")).hexdigest()
