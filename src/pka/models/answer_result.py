from dataclasses import dataclass, field

from pka.models.citation_validation_result import CitationValidationResult


@dataclass
class CitedSource:
    id: str
    source: str
    section: str


@dataclass
class AnswerResult:
    answer: str
    sources: list[CitedSource] = field(default_factory=list)
    citations: CitationValidationResult | None = None

    @property
    def validation_warning(self) -> str | None:
        if self.citations is None:
            return None
        if self.citations.invalid_ids:
            invalid_ids = ", ".join(self.citations.invalid_ids)
            return f"Citation validation failed. IDs outside the retrieved passages: {invalid_ids}."
        if not self.citations.cited_ids:
            return "Unsupported answer. No passage citations were found."
        return None
