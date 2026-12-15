from collections.abc import Iterator

from pka.chunking._shared import build_chunks, validate_config
from pka.models.chunk import Chunk
from pka.models.chunk_config import ChunkConfig
from pka.models.document import Document
from pka.models.enums.chunking_enums import ChunkingStrategy


SEPARATORS = ("\n\n", "\n", ". ", " ")
_ALGORITHM_VERSION = 1


class RecursiveChunker:
    """Chunk each extraction unit at natural boundaries with zero overlap."""

    def __init__(self, chunk_config: ChunkConfig):
        """Store the configuration for validation when chunking a document."""
        self.chunk_config = chunk_config

    def chunk(self, document: Document) -> list[Chunk]:
        """Return chunks in source order with offsets local to each unit.

        Prefer paragraph, line, sentence, and space boundaries in that order.
        Raise ValueError if the configuration is invalid or overlap is nonzero.
        """
        config = self.chunk_config
        validate_config(config, ChunkingStrategy.RECURSIVE, "RecursiveChunker")
        if config.overlap != 0:
            raise ValueError("RecursiveChunker requires zero overlap")

        return build_chunks(document, config, _unit_spans, algorithm_version=_ALGORITHM_VERSION)


def _unit_spans(text: str, config: ChunkConfig) -> Iterator[tuple[int, int]]:
    """Split one unit into contiguous ranges and pack neighbors that fit."""
    spans = _split(text, 0, len(text), config.chunk_size)
    return _pack(spans, config.chunk_size)


def _split(
    text: str, start: int, end: int, chunk_size: int, separator_index: int = 0
) -> Iterator[tuple[int, int]]:
    """Yield half-open ranges into the original text, including the separators.

    Keep a range whole if it fits. Try finer separators for oversized ranges,
    then use character windows once the separator list is exhausted.
    """
    if end - start <= chunk_size:
        if start < end:
            yield start, end
        return

    if separator_index == len(SEPARATORS):
        for offset in range(start, end, chunk_size):
            yield offset, min(offset + chunk_size, end)
        return

    separator = SEPARATORS[separator_index]
    while start < end:
        match = text.find(separator, start, end)
        # Keep the separator in the preceding span so the ranges stay contiguous.
        boundary = end if match == -1 else match + len(separator)
        yield from _split(text, start, boundary, chunk_size, separator_index + 1)
        start = boundary


def _pack(spans: Iterator[tuple[int, int]], chunk_size: int) -> Iterator[tuple[int, int]]:
    """Greedily merge contiguous ranges until the next would exceed the size limit."""
    packed_start, packed_end = next(spans, (0, 0))
    for start, end in spans:
        if end - packed_start > chunk_size:
            yield packed_start, packed_end
            packed_start = start
        packed_end = end
    if packed_start < packed_end:
        yield packed_start, packed_end
