from pathlib import Path


class DocumentLoader:
    _SUPPORTED_EXTENSIONS = frozenset({".pdf", ".md", ".txt"})

    def __init__(self, source_directory: Path):
        self.source_directory = source_directory.absolute()
        self.skipped_files: tuple[Path, ...] = ()

    def discover_documents(self) -> list[Path]:
        """Return absolute paths and record unsupported files in skipped_files."""
        source_root = self.source_directory.resolve(strict=True)
        if not source_root.is_dir():
            raise NotADirectoryError(self.source_directory)

        documents: list[Path] = []
        skipped_files: list[Path] = []
        for path in sorted(self.source_directory.rglob("*", recurse_symlinks=False)):
            # File symlinks can appear even when globbing skips directory symlinks.
            target = path.resolve()
            if not target.is_relative_to(source_root) or not target.is_file():
                continue

            if path.suffix.lower() in self._SUPPORTED_EXTENSIONS:
                documents.append(path)
            else:
                skipped_files.append(path)

        self.skipped_files = tuple(skipped_files)
        return documents
