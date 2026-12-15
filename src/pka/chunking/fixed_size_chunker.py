from collections.abc import Iterator

from pka.chunking._shared import build_chunks, validate_config
from pka.models.chunk import Chunk
from pka.models.chunk_config import ChunkConfig
from pka.models.document import Document
from pka.models.enums.chunking_enums import ChunkingStrategy


_ALGORITHM_VERSION = 1


class FixedSizeChunker:
    """Chunk each extraction unit into character windows with optional overlap."""

    def __init__(self, chunk_config: ChunkConfig):
        """Store the configuration for validation when chunking a document."""
        self.chunk_config = chunk_config

    def chunk(self, document: Document) -> list[Chunk]:
        """Return fixed-size chunks in source order with offsets local to each unit.

        Raise ValueError for an invalid configuration. Overlap must be
        nonnegative and strictly smaller than the chunk size.
        """
        config = self.chunk_config
        validate_config(config, ChunkingStrategy.FIXED_SIZE, "FixedSizeChunker")
        if not 0 <= config.overlap < config.chunk_size:
            raise ValueError("overlap must be nonnegative and smaller than chunk_size")

        return build_chunks(document, config, _unit_spans, algorithm_version=_ALGORITHM_VERSION)


def _unit_spans(text: str, config: ChunkConfig) -> Iterator[tuple[int, int]]:
    """Yield half-open windows that advance by the chunk size minus overlap."""
    step = config.chunk_size - config.overlap
    unit_size = len(text)
    for start in range(0, unit_size, step):
        end = min(start + config.chunk_size, unit_size)
        yield start, end
        # Later windows would only repeat text once a window reaches the unit's end.
        if end == unit_size:
            break
