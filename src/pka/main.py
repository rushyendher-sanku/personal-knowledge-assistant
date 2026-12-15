import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from pka.chunking.fixed_size_chunker import FixedSizeChunker
from pka.chunking.recursive_chunker import RecursiveChunker
from pka.config import OpenRouterSettings
from pka.corpus import Corpus
from pka.ingestion.document_ingestor import DocumentIngestor
from pka.ingestion.document_loader import DocumentLoader
from pka.llm.openrouter_client import OpenRouterClient
from pka.models.chunk import Chunk
from pka.models.chunk_config import ChunkConfig
from pka.models.enums.chunking_enums import ChunkingStrategy, SizeUnit
from pka.models.ingestion_result import (
    BatchIngestionResult,
    IngestionErrorCode,
    IngestionResult,
    IngestionStatus,
)
from pka.models.passage import Passage
from pka.orchestrator import Orchestrator
from pka.passage_adapter import to_passage
from pka.prompt_builder import PromptBuilder
from pka.retriever import LexicalRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask the knowledge base a question, ingest documents, or retrieve passages."
    )
    parser.add_argument("prompt", nargs="?", default="Does KV cache eliminate all attention computations?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preview-prompt",
        action="store_true",
        help="Print the messages built from lexical retrieval.",
    )
    mode.add_argument(
        "--ingest", type=Path, metavar="SOURCE_DIRECTORY",
        help="Ingest documents recursively and print a summary.",
    )
    mode.add_argument(
        "--retrieve", type=Path, metavar="SOURCE_DIRECTORY",
        help="Ingest documents and print lexical matches with their source locations.",
    )
    parser.add_argument(
        "--chunk-strategy", type=ChunkingStrategy,
        choices=[strategy.value for strategy in ChunkingStrategy],
        default=ChunkingStrategy.RECURSIVE,
        help="Chunking strategy for --retrieve (default: recursive).",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=400,
        help="Maximum chunk size in characters for --retrieve (default: 400).",
    )
    args = parser.parse_args()

    if args.ingest is not None:
        _print_ingestion_summary(args.ingest)
        return

    if args.retrieve is not None:
        if args.chunk_size <= 0:
            parser.error("--chunk-size must be positive")
        config = ChunkConfig(
            strategy=args.chunk_strategy, chunk_size=args.chunk_size, size_unit=SizeUnit.CHARACTER
        )
        _print_retrieved_passages(args.retrieve, args.prompt, config)
        return

    passages_path = Path(__file__).resolve().parents[2] / "data" / "passages.json"
    corpus = Corpus(passages_path)
    retriever = LexicalRetriever(corpus.get_knowledge_base())

    if args.preview_prompt:
        retrieved_passages = retriever.retrieve(args.prompt)
        messages = PromptBuilder().build(args.prompt, retrieved_passages)
        print("\n\n".join(f"[{message['role']}]\n{message['content']}" for message in messages))
        return

    orchestrator = Orchestrator(
        retriever, lambda: OpenRouterClient(OpenRouterSettings.from_env())
    )
    try:
        result = asyncio.run(orchestrator.answer(args.prompt))
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None

    if warning := result.validation_warning:
        print(f"Warning: {warning}\n")
    print(result.answer)
    if result.sources:
        print("\nCited sources")
        for source in result.sources:
            print(f"- [{source.id}] {source.section} — {source.source}")


def _ingest_directory(source_directory: Path) -> tuple[Path, BatchIngestionResult]:
    """Discover and ingest supported files, recording unsupported files as skipped."""
    start = perf_counter()
    loader = DocumentLoader(source_directory)
    try:
        paths = loader.discover_documents()
        ingestor = DocumentIngestor(loader.source_directory)
    except OSError as error:
        raise SystemExit(f"Could not open source directory {source_directory}: {error}") from None

    batch = ingestor.ingest_batch(paths)
    batch.results.extend(
        IngestionResult(
            path=path,
            status=IngestionStatus.SKIPPED,
            error_code=IngestionErrorCode.UNSUPPORTED_FORMAT,
            error_message="Unsupported document extension.",
        )
        for path in loader.skipped_files
    )
    batch.elapsed_seconds = perf_counter() - start
    return loader.source_directory, batch


def _print_ingestion_summary(source_directory: Path) -> None:
    """Print per-file outcomes and aggregate ingestion counts."""
    root, batch = _ingest_directory(source_directory)

    for result in sorted(batch.results, key=lambda result: result.path):
        path = result.path.relative_to(root)
        detail = f" ({result.error_code}) {result.error_message}" if result.error_code else ""
        print(f"{result.status:15} {path.as_posix()}{detail}")

    counts = ", ".join(f"{status}={count}" for status, count in batch.counts.items())
    print(f"Processed {len(batch.results)} files in {batch.elapsed_seconds:.3f}s ({counts})")


def _print_retrieved_passages(source_directory: Path, query: str, config: ChunkConfig) -> None:
    """Retrieve passages from ingested documents and print their original source ranges."""
    chunker = (
        FixedSizeChunker(config)
        if config.strategy == ChunkingStrategy.FIXED_SIZE
        else RecursiveChunker(config)
    )
    _, batch = _ingest_directory(source_directory)
    chunks_by_id: dict[str, Chunk] = {}
    passages: list[Passage] = []
    for result in batch.results:
        document = result.document
        if document is None or result.status not in (
            IngestionStatus.SUCCESS, IngestionStatus.PARTIAL_SUCCESS
        ):
            continue
        for chunk in chunker.chunk(document):
            passage = to_passage(chunk, source_path=document.source_path)
            passages.append(passage)
            # Resolve retrieval IDs back to the chunk for page and offset metadata.
            chunks_by_id[passage.id] = chunk

    if not passages:
        print("No usable passages were indexed.")
        return

    matches = LexicalRetriever(passages).retrieve(query)
    if not matches:
        print("No matching passages found.")
        return

    for match in matches:
        passage = match.passage
        print(f"[{passage.id}] {passage.source} (score {match.score})")
        for span in chunks_by_id[passage.id].source_spans:
            location = f"page {span.page_number}" if span.page_number is not None else "text unit"
            print(f"  {location}, characters [{span.start_offset}, {span.end_offset})")
        print(f"{passage.text}\n")


if __name__ == "__main__":
    main()
