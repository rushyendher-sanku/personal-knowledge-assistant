
from pydantic import BaseModel, Field

from pka.models.enums.chunking_enums import ChunkingStrategy, SizeUnit


class ChunkConfig(BaseModel):
    strategy: ChunkingStrategy
    chunk_size: int = Field(ge=0)
    overlap: int = Field(ge=0, default=0)
    size_unit: SizeUnit