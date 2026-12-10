import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from pka.config import OpenRouterSettings
from pka.corpus import Corpus
from pka.ingestion.document_ingestor import DocumentIngestor
from pka.ingestion.document_loader import DocumentLoader
from pka.llm.openrouter_client import OpenRouterClient
from pka.models.ingestion_result import IngestionErrorCode, IngestionResult, IngestionStatus
from pka.orchestrator import Orchestrator
from pka.prompt_builder import PromptBuilder
from pka.retriever import LexicalRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask the knowledge base a question, preview a prompt, or ingest documents."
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
    args = parser.parse_args()

    if args.ingest is not None:
        _print_ingestion_summary(args.ingest)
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


def _print_ingestion_summary(source_directory: Path) -> None:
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

    for result in sorted(batch.results, key=lambda result: result.path):
        path = result.path.relative_to(loader.source_directory)
        detail = f" ({result.error_code}) {result.error_message}" if result.error_code else ""
        print(f"{result.status:15} {path.as_posix()}{detail}")

    counts = ", ".join(f"{status}={count}" for status, count in batch.counts.items())
    print(f"Processed {len(batch.results)} files in {batch.elapsed_seconds:.3f}s ({counts})")


if __name__ == "__main__":
    main()
