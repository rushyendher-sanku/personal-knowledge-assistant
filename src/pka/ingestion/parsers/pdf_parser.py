import pymupdf
from pymupdf import mupdf

from pka.ingestion.errors import IngestionError
from pka.ingestion.parsers.base_parser import BaseParser
from pka.models.extracted_doc_unit import ExtractedDocUnit
from pka.models.ingestion_result import IngestionErrorCode


class PDFParser(BaseParser):
    def parse(self, content: bytes) -> list[ExtractedDocUnit]:
        """Return one unit per page, or an empty list for a zero-page PDF."""
        units: list[ExtractedDocUnit] = []
        with pymupdf.open(stream=content, filetype="pdf") as document:
            if not document.is_pdf:
                raise IngestionError(IngestionErrorCode.UNSUPPORTED_FORMAT, "Expected PDF content.")
            if document.needs_pass:
                raise IngestionError(
                    IngestionErrorCode.ENCRYPTED_PDF, "Password-protected PDFs are unsupported."
                )

            for page_index in range(document.page_count):
                try:
                    text = document.get_page_text(page_index)
                except (pymupdf.FileDataError, mupdf.FzErrorFormat, mupdf.FzErrorSyntax):
                    text = ""
                    warnings = ["PAGE_EXTRACTION_FAILED"]
                else:
                    warnings = [] if text.strip() else ["NO_EXTRACTABLE_TEXT"]

                units.append(
                    ExtractedDocUnit(page_number=page_index + 1, text=text, warnings=warnings)
                )

        return units
