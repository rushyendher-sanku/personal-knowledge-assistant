from pydantic import BaseModel, Field

from pka.models.chunk import Chunk


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
