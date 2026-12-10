from pka.ingestion.parsers.base_parser import BaseParser
from pka.models.extracted_doc_unit import ExtractedDocUnit


class TextParser(BaseParser):
    def parse(self, content: bytes) -> list[ExtractedDocUnit]:
        text = content.decode("utf-8-sig")
        warnings = [] if text.strip() else ["EMPTY_CONTENT"]
        return [ExtractedDocUnit(text=text, page_number=None, warnings=warnings)]
