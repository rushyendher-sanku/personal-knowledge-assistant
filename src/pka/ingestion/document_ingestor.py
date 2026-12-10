from hashlib import sha256
from pathlib import Path
from stat import S_ISREG
from time import perf_counter

import pymupdf
from pymupdf import mupdf

from pka.ingestion.errors import IngestionError
from pka.ingestion.parsers.base_parser import BaseParser
from pka.ingestion.parsers.pdf_parser import PDFParser
from pka.ingestion.parsers.text_parser import TextParser
from pka.ingestion.text_preprocessor import TextPreprocessor
from pka.models.document import Document, DocumentType
from pka.models.extracted_doc_unit import ExtractedDocUnit
from pka.models.ingestion_result import (
    BatchIngestionResult,
    IngestionErrorCode,
    IngestionResult,
    IngestionStatus,
)


class DocumentIngestor:
    def __init__(self, source_directory: Path, *, max_file_size_bytes: int = 50 * 1024**2):
        if max_file_size_bytes <= 0:
            raise ValueError("The file size limit must be positive.")

        self.source_directory = source_directory.absolute()
        self._source_root = self.source_directory.resolve(strict=True)
        if not self._source_root.is_dir():
            raise NotADirectoryError(source_directory)

        self.max_file_size_bytes = max_file_size_bytes
        text_parser = TextParser()
        self._parsers: dict[str, tuple[DocumentType, BaseParser]] = {
            ".pdf": ("pdf", PDFParser()),
            ".txt": ("text", text_parser),
            ".md": ("md", text_parser),
        }

    def ingest(self, path: Path) -> Document:
        """Ingest an absolute path or resolve a relative path from the source directory."""
        candidate = self.source_directory / path

        if candidate.is_relative_to(self.source_directory):
            relative_path = candidate.relative_to(self.source_directory)
        elif candidate.is_relative_to(self._source_root):
            relative_path = candidate.relative_to(self._source_root)
        else:
            raise IngestionError(
                IngestionErrorCode.FILE_ACCESS_ERROR, f"File is outside the source directory: {path}"
            )

        target = candidate.resolve(strict=True)
        if not target.is_relative_to(self._source_root):
            raise IngestionError(
                IngestionErrorCode.FILE_ACCESS_ERROR, f"File is outside the source directory: {path}"
            )
        if ".." in relative_path.parts:
            relative_path = target.relative_to(self._source_root)

        extension = relative_path.suffix.lower()
        if extension not in self._parsers:
            raise IngestionError(
                IngestionErrorCode.UNSUPPORTED_FORMAT, f"Unsupported document extension: {relative_path}"
            )
        document_type, parser = self._parsers[extension]

        file_info = target.stat()
        if not S_ISREG(file_info.st_mode):
            raise IngestionError(IngestionErrorCode.FILE_ACCESS_ERROR, f"Expected a regular file: {path}")
        size_error = f"File exceeds the {self.max_file_size_bytes}-byte size limit: {path}"
        if file_info.st_size > self.max_file_size_bytes:
            raise IngestionError(IngestionErrorCode.FILE_TOO_LARGE, size_error)

        with target.open("rb") as source:
            content = source.read(self.max_file_size_bytes + 1)
        if len(content) > self.max_file_size_bytes:
            raise IngestionError(IngestionErrorCode.FILE_TOO_LARGE, size_error)

        source_path = relative_path.as_posix()
        return Document(
            id=sha256(source_path.encode("utf-8")).hexdigest(),
            source_path=source_path,
            document_type=document_type,
            content_hash=sha256(content).hexdigest(),
            extraction_units=[self._normalize_unit(unit) for unit in parser.parse(content)],
        )

    def ingest_batch(self, paths: list[Path]) -> BatchIngestionResult:
        """Ingest paths in order and report expected failures per file."""
        start = perf_counter()
        results = [self._ingest_result(path) for path in paths]
        return BatchIngestionResult(results=results, elapsed_seconds=perf_counter() - start)

    def _ingest_result(self, path: Path) -> IngestionResult:
        try:
            document = self.ingest(path)
        except IngestionError as error:
            code, message = error.code, str(error)
        except FileNotFoundError:
            code, message = IngestionErrorCode.FILE_NOT_FOUND, "Source file was not found."
        except OSError:
            code, message = IngestionErrorCode.FILE_ACCESS_ERROR, "Source file could not be accessed."
        except UnicodeDecodeError:
            code, message = IngestionErrorCode.INVALID_ENCODING, "Source file is not valid UTF-8."
        except (pymupdf.FileDataError, mupdf.FzErrorFormat, mupdf.FzErrorSyntax):
            code, message = IngestionErrorCode.PDF_PARSE_ERROR, "PDF could not be parsed."
        else:
            units = document.extraction_units
            if not any(unit.text.strip() for unit in units):
                return IngestionResult(
                    path=path,
                    status=IngestionStatus.FAILED,
                    document=document,
                    error_code=IngestionErrorCode.NO_USABLE_CONTENT,
                    error_message="No usable text was extracted.",
                )

            status = IngestionStatus.SUCCESS
            if any(unit.warnings or not unit.text.strip() for unit in units):
                status = IngestionStatus.PARTIAL_SUCCESS
            return IngestionResult(path=path, status=status, document=document)

        status = IngestionStatus.FAILED
        if code is IngestionErrorCode.UNSUPPORTED_FORMAT:
            status = IngestionStatus.SKIPPED
        return IngestionResult(path=path, status=status, error_code=code, error_message=message)

    @staticmethod
    def _normalize_unit(unit: ExtractedDocUnit) -> ExtractedDocUnit:
        text = TextPreprocessor.normalize(unit.text)
        warnings = unit.warnings.copy()
        if not text.strip() and unit.text.strip():
            warnings.append("EMPTY_AFTER_NORMALIZATION")
        return unit.model_copy(update={"text": text, "warnings": warnings})
