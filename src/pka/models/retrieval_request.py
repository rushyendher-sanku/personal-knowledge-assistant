from pydantic import BaseModel, Field, field_validator

from pka.models.retrieval_filter import RetrievalFilter


class RetrievalRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=100)
    score_threshold: float | None = Field(default=None, ge=-1, le=1)
    filters: RetrievalFilter | None = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, query: str) -> str:
        if not query.strip():
            raise ValueError("Query must contain non-whitespace characters")
        return query
