import re

from pka.models.citation_validation_result import CitationValidationResult
from pka.models.retrieved_passage import RetrievedPassage

_CITATION_PATTERN = re.compile(r"\[\s*(P[0-9]+(?:\s*,\s*P[0-9]+)*)\s*\]")


class CitationValidator:
    def validate(
        self, answer: str, retrieved_passages: list[RetrievedPassage]
    ) -> CitationValidationResult:
        cited_ids = self._fetch_citations_from_answer(answer)
        retrieved_ids = {result.passage.id for result in retrieved_passages}
        valid_ids = []
        invalid_ids = []
        for passage_id in cited_ids:
            if passage_id in retrieved_ids:
                valid_ids.append(passage_id)
            else:
                invalid_ids.append(passage_id)
        return CitationValidationResult(
            valid_ids=valid_ids,
            cited_ids=cited_ids,
            invalid_ids=invalid_ids,
        )

    @staticmethod
    def _fetch_citations_from_answer(answer: str) -> list[str]:
        passage_ids = (
            passage_id.strip()
            for match in _CITATION_PATTERN.finditer(answer)
            for passage_id in match.group(1).split(",")
        )
        return list(dict.fromkeys(passage_ids))
