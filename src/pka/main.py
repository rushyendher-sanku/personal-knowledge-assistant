import argparse
import asyncio
from pathlib import Path

from pka.config import OpenRouterSettings
from pka.corpus import Corpus
from pka.llm.openrouter_client import OpenRouterClient
from pka.orchestrator import Orchestrator
from pka.prompt_builder import PromptBuilder
from pka.retriever import LexicalRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask the knowledge base a question or preview a grounded prompt."
    )
    parser.add_argument("prompt", nargs="?", default="Does KV cache eliminate all attention computations?")
    parser.add_argument(
        "--preview-prompt",
        action="store_true",
        help="Print the messages built from lexical retrieval.",
    )
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
