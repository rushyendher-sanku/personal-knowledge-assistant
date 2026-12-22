from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field


def _validate_id(value: str) -> str:
    if not value.strip():
        raise ValueError("ID must contain non-whitespace characters")
    return value


RetrievalId = Annotated[str, AfterValidator(_validate_id)]


class RetrievalFilter(BaseModel):
    """Match any ID within each supplied field and require all supplied fields.

    A field set to None imposes no restriction.
    """

    document_ids: list[RetrievalId] | None = Field(default=None, min_length=1)
    chunk_ids: list[RetrievalId] | None = Field(default=None, min_length=1)
