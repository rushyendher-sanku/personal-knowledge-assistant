from pydantic import BaseModel, Field


class ExtractedDocUnit(BaseModel):
    page_number: int | None = Field(default=None, gt=0)
    text: str
    warnings: list[str] = Field(default_factory=list)