from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from pka.models.document import Document


class IngestionStatus(StrEnum):
    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class IngestionErrorCode(StrEnum):
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    FILE_ACCESS_ERROR = "FILE_ACCESS_ERROR"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    INVALID_ENCODING = "INVALID_ENCODING"
    PDF_PARSE_ERROR = "PDF_PARSE_ERROR"
    ENCRYPTED_PDF = "ENCRYPTED_PDF"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    NO_USABLE_CONTENT = "NO_USABLE_CONTENT"


@dataclass
class IngestionResult:
    path: Path
    status: IngestionStatus
    document: Document | None = None
    error_code: IngestionErrorCode | None = None
    error_message: str | None = None


@dataclass
class BatchIngestionResult:
    results: list[IngestionResult] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def counts(self) -> dict[IngestionStatus, int]:
        counts = Counter(result.status for result in self.results)
        return {status: counts[status] for status in IngestionStatus}
