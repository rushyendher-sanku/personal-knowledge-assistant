from typing import Self

from pydantic import BaseModel, Field, model_validator


class SourceSpan(BaseModel):
    extraction_unit_index: int = Field(ge=0)
    page_number: int | None = Field(ge=0, default=0)
    start_offset: int = Field(ge=0)
    end_offset: int

    @model_validator(mode="after")
    def validate_offsets(self) -> Self:
        if self.end_offset <= self.start_offset:
            raise ValueError("end_offset must be greater than start_offset")
        return self
