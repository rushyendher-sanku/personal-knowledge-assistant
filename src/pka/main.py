import argparse
import asyncio
import os
from contextlib import closing
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from pka.chunking.fixed_size_chunker import FixedSizeChunker
from pka.chunking.recursive_chunker import RecursiveChunker
from pka.config import OpenRouterSettings
from pka.embeddings.sentence_transformer_embedding_provider import SentenceTransformerEmbeddingProvider
from pka.ingestion.document_ingestor import DocumentIngestor
from pka.ingestion.document_loader import DocumentLoader
from pka.llm.openrouter_client import OpenRouterClient
from pka.models.chunk import Chunk
from pka.models.chunk_config import ChunkConfig
from pka.models.embedding_config import EmbeddingConfig
from pka.models.enums.chunking_enums import ChunkingStrategy, SizeUnit
from pka.models.ingestion_result import (
    BatchIngestionResult,
    IngestionErrorCode,
    IngestionResult,
    IngestionStatus,
)
from pka.models.retrieval_request import RetrievalRequest
from pka.models.retrieved_chunk import RetrievedChunk
from pka.models.vector_store_config import DistanceMetric, VectorStoreConfig
from pka.orchestrator import Orchestrator
from pka.prompt_builder import INSUFFICIENT_EVIDENCE_ANSWER, PromptBuilder
from pka.retrieval.semantic_retriever import SemanticRetriever
from pka.vector_store.qdrant_vector_store import QdrantVectorStore


_DEFAULT_SOURCE_DIRECTORY = Path(__file__).resolve().parents[2] / "data"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask the knowledge base a question, ingest documents, or retrieve passages."
    )
    parser.add_argument("prompt", nargs="?", default="Does KV cache eliminate all attention computations?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preview-prompt",
        action="store_true",
        help="Print the messages built from semantic retrieval over the data directory.",
    )
    mode.add_argument(
        "--ingest", type=Path, nargs="?", const=_DEFAULT_SOURCE_DIRECTORY, metavar="SOURCE_DIRECTORY",
        help="Ingest documents recursively and print a summary (default source: data directory).",
    )
    mode.add_argument(
        "--retrieve", type=Path, nargs="?", const=_DEFAULT_SOURCE_DIRECTORY, metavar="SOURCE_DIRECTORY",
        help="Print semantic matches and source locations (default source: data directory).",
    )
    parser.add_argument(
        "--chunk-strategy", type=ChunkingStrategy,
        choices=[strategy.value for strategy in ChunkingStrategy],
        default=ChunkingStrategy.RECURSIVE,
        help="Chunking strategy for semantic retrieval (default: recursive).",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=400,
        help="Maximum chunk size in characters for semantic retrieval (default: 400).",
    )
    args = parser.parse_args()

    if args.ingest is not None:
        _print_ingestion_summary(args.ingest)
        return

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if not args.prompt.strip():
        parser.error("prompt must contain non-whitespace text")
    request = RetrievalRequest(query=args.prompt)
    config = ChunkConfig(
        strategy=args.chunk_strategy, chunk_size=args.chunk_size, size_unit=SizeUnit.CHARACTER
    )
    chunks, source_paths = _load_chunks(args.retrieve or _DEFAULT_SOURCE_DIRECTORY, config)
    if not chunks:
        if args.retrieve is not None:
            print("No usable passages were indexed.")
        elif args.preview_prompt:
            _print_messages(PromptBuilder().build(request.query, []))
        else:
            print(INSUFFICIENT_EVIDENCE_ANSWER)
        return

    try:
        provider = SentenceTransformerEmbeddingProvider(EmbeddingConfig())
        metadata = provider.embedding_metadata
        load_dotenv()
        store_config = VectorStoreConfig(
            url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=os.getenv("QDRANT_COLLECTION", "pka_chunks"),
            distance_metric=DistanceMetric.COSINE,
            embedding_metadata=metadata,
            batch_size=128,
        )
        store = QdrantVectorStore(
            store_config, query_chunk_ids=(chunk.chunk_id for chunk in chunks)
        )
        with closing(store):
            store.initialize()
            vectors = provider.embed_documents([chunk.text for chunk in chunks])
            store.upsert(chunks, vectors, embedding_metadata=metadata)
            retriever = SemanticRetriever(provider, store)

            if args.retrieve is not None:
                _print_retrieved_chunks(retriever.retrieve(request), source_paths)
                return

            orchestrator = Orchestrator(
                retriever,
                lambda: OpenRouterClient(OpenRouterSettings.from_env()),
                source_paths=source_paths,
            )
            if args.preview_prompt:
                passages = orchestrator.retrieve_passages(request)
                _print_messages(orchestrator.prompt_builder.build(request.query, passages))
                return

            result = asyncio.run(orchestrator.answer(request))
    except (OSError, ValueError, RuntimeError, ResponseHandlingException, UnexpectedResponse) as error:
        raise SystemExit(str(error)) from None

    if warning := result.validation_warning:
        print(f"Warning: {warning}\n")
    print(result.answer)
    if result.sources:
        print("\nCited sources")
        for source in result.sources:
            location = f"{source.section} — {source.source}" if source.section else source.source
            print(f"- [{source.id}] {location}")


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


def _load_chunks(source_directory: Path, config: ChunkConfig) -> tuple[list[Chunk], dict[str, str]]:
    """Chunk usable documents and keep their paths available for citations."""
    chunker = (
        FixedSizeChunker(config)
        if config.strategy == ChunkingStrategy.FIXED_SIZE
        else RecursiveChunker(config)
    )
    _, batch = _ingest_directory(source_directory)
    chunks: list[Chunk] = []
    source_paths: dict[str, str] = {}
    for result in batch.results:
        document = result.document
        if document is None or result.status not in (
            IngestionStatus.SUCCESS, IngestionStatus.PARTIAL_SUCCESS
        ):
            continue
        chunks.extend(chunker.chunk(document))
        source_paths[document.id] = document.source_path
    return chunks, source_paths


def _print_retrieved_chunks(matches: list[RetrievedChunk], source_paths: dict[str, str]) -> None:
    for match in matches:
        chunk = match.chunk
        print(f"[{chunk.chunk_id}] {source_paths[chunk.document_id]} (score {match.score:.4f})")
        for span in chunk.source_spans:
            location = f"page {span.page_number}" if span.page_number is not None else "text unit"
            print(f"  {location}, characters [{span.start_offset}, {span.end_offset})")
        print(f"{chunk.text}\n")


def _print_messages(messages: list[dict[str, str]]) -> None:
    print("\n\n".join(f"[{message['role']}]\n{message['content']}" for message in messages))


if __name__ == "__main__":
    main()
