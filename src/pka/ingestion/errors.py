from pka.models.ingestion_result import IngestionErrorCode


class IngestionError(ValueError):
    def __init__(self, code: IngestionErrorCode, message: str):
        super().__init__(message)
        self.code = code
