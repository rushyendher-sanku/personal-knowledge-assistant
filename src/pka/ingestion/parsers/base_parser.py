from abc import ABC, abstractmethod

from pka.models.extracted_doc_unit import ExtractedDocUnit


class BaseParser(ABC):
    @abstractmethod
    def parse(self, content: bytes) -> list[ExtractedDocUnit]:
        """Extract raw text units, including page numbers and warnings where applicable."""
        raise NotImplementedError
