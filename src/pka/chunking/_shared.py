from collections.abc import Callable, Iterable

from pka.chunking.identity import chunk_id, config_version
from pka.models.chunk import Chunk
from pka.models.chunk_config import ChunkConfig
from pka.models.document import Document
from pka.models.enums.chunking_enums import ChunkingStrategy, SizeUnit
from pka.models.source_span import SourceSpan


def validate_config(
    config: ChunkConfig, strategy: ChunkingStrategy, chunker_name: str
) -> None:
    """Raise ValueError for a strategy mismatch, unsupported unit, or invalid size."""
    if config.strategy != strategy:
        raise ValueError(f"{chunker_name} requires the {strategy.value} strategy")
    if config.size_unit != SizeUnit.CHARACTER:
        raise ValueError(f"{chunker_name} requires the character size unit")
    if config.chunk_size <= 0:
        raise ValueError("chunk_size must be positive")


def build_chunks(
    document: Document,
    config: ChunkConfig,
    unit_spans: Callable[[str, ChunkConfig], Iterable[tuple[int, int]]],
    *,
    algorithm_version: int,
) -> list[Chunk]:
    """Build chunks from a strategy's half-open character ranges for each unit.

    Preserve source order, offsets, and extraction warnings. Skip whitespace-only
    slices, leaving their unit's warnings on the source document.
    """
    version = config_version(config, algorithm_version=algorithm_version)
    chunks: list[Chunk] = []
    for unit_index, unit in enumerate(document.extraction_units):
        for start, end in unit_spans(unit.text, config):
            text = unit.text[start:end]
            # Check for blank text while keeping whitespace in emitted slices intact.
            if not text.strip():
                continue
            source_spans = [
                SourceSpan(
                    extraction_unit_index=unit_index,
                    page_number=unit.page_number,
                    start_offset=start,
                    end_offset=end,
                )
            ]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id(document.id, document.content_hash, version, source_spans),
                    document_id=document.id,
                    content_hash=document.content_hash,
                    chunk_index=len(chunks),
                    text=text,
                    source_spans=source_spans,
                    strategy=config.strategy,
                    config_version=version,
                    size_unit=config.size_unit,
                    warnings=unit.warnings.copy(),
                )
            )
    return chunks
