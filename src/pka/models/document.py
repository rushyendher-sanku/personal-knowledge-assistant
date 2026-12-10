from typing import Literal

from pydantic import BaseModel

from pka.models.extracted_doc_unit import ExtractedDocUnit


DocumentType = Literal["text", "pdf", "md"]


class Document(BaseModel):
    id: str
    source_path: str
    document_type: DocumentType
    content_hash: str
    extraction_units: list[ExtractedDocUnit]
