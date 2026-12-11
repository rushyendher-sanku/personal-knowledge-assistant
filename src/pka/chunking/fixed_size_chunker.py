from pka.chunking.identity import chunk_id, config_version
from pka.models.chunk import Chunk
from pka.models.chunk_config import ChunkConfig
from pka.models.document import Document
from pka.models.enums.chunking_enums import ChunkingStrategy, SizeUnit
from pka.models.source_span import SourceSpan


_ALGORITHM_VERSION = 1


class FixedSizeChunker:
    def __init__(self, chunk_config: ChunkConfig):
        self.chunk_config = chunk_config

    def chunk(self, document: Document) -> list[Chunk]:
        """Split each extraction unit and copy its warnings to every emitted chunk.

        Warnings for units that yield no chunks remain on the source document.
        """
        config = self.chunk_config
        if config.strategy != ChunkingStrategy.FIXED_SIZE:
            raise ValueError("FixedSizeChunker requires the fixed_size strategy")
        if config.size_unit != SizeUnit.CHARACTER:
            raise ValueError("FixedSizeChunker requires the character size unit")
        if config.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= config.overlap < config.chunk_size:
            raise ValueError("overlap must be nonnegative and smaller than chunk_size")

        version = config_version(config, algorithm_version=_ALGORITHM_VERSION)
        step = config.chunk_size - config.overlap
        chunks: list[Chunk] = []
        for unit_index, unit in enumerate(document.extraction_units):
            unit_size = len(unit.text)
            for start in range(0, unit_size, step):
                end = min(start + config.chunk_size, unit_size)
                text = unit.text[start:end]
                if text.strip():
                    spans = [
                        SourceSpan(
                            extraction_unit_index=unit_index,
                            page_number=unit.page_number,
                            start_offset=start,
                            end_offset=end,
                        )
                    ]
                    chunks.append(
                        Chunk(
                            chunk_id=chunk_id(document.id, document.content_hash, version, spans),
                            document_id=document.id,
                            content_hash=document.content_hash,
                            chunk_index=len(chunks),
                            text=text,
                            source_spans=spans,
                            strategy=config.strategy,
                            config_version=version,
                            size_unit=config.size_unit,
                            warnings=unit.warnings.copy(),
                        )
                    )
                if end == unit_size:
                    break
        return chunks
