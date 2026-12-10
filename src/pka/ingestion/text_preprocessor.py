class TextPreprocessor:

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize line endings and remove null and bell characters."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        return text.replace("\x00", "").replace("\x07", "")
