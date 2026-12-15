from pka.models.chunk import Chunk
from pka.models.passage import Passage


def to_passage(chunk: Chunk, *, source_path: str) -> Passage:
    """Expose a chunk's ID, source path, section, and text to lexical retrieval."""
    return Passage(
        id=chunk.chunk_id,
        source=source_path,
        section=" > ".join(chunk.section_path),
        text=chunk.text,
    )
