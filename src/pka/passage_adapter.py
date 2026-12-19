from pka.models.chunk import Chunk
from pka.models.passage import Passage


def to_passage(chunk: Chunk, *, source_path: str, passage_id: str | None = None) -> Passage:
    """Expose a chunk's source, section, and text under a passage ID."""
    return Passage(
        id=chunk.chunk_id if passage_id is None else passage_id,
        source=source_path,
        section=" > ".join(chunk.section_path),
        text=chunk.text,
    )
