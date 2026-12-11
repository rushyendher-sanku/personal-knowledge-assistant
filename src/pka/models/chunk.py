from pydantic import AliasChoices, BaseModel, Field, computed_field, field_validator

from pka.models.enums.chunking_enums import ChunkingStrategy, SizeUnit
from pka.models.source_span import SourceSpan


class Chunk(BaseModel):
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    content_hash: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    text: str
    source_spans: list[SourceSpan] = Field(min_length=1)
    section_path: list[str] = Field(
        default_factory=list
    )
    strategy: ChunkingStrategy
    config_version: str = Field(min_length=1)
    size_unit: SizeUnit
    warnings: list[str] = Field(default_factory=list)

    @field_validator("text")
    @classmethod
    def validate_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("Chunk text must contain non-whitespace characters")
        return text

    @computed_field
    @property
    def size(self) -> int:
        return len(self.text)
