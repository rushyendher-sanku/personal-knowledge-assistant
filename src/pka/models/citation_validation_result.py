from dataclasses import dataclass

@dataclass
class CitationValidationResult:
    cited_ids: list[str]
    valid_ids: list[str]
    invalid_ids: list[str]