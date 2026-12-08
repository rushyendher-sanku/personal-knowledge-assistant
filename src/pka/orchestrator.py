from collections.abc import Callable

from pka.llm.openrouter_client import OpenRouterClient
from pka.models.answer_result import AnswerResult, CitedSource
from pka.prompt_builder import INSUFFICIENT_EVIDENCE_ANSWER, PromptBuilder
from pka.retriever import LexicalRetriever
from pka.validator.citation_validator import CitationValidator


class Orchestrator:
    def __init__(
        self,
        retriever: LexicalRetriever,
        llm_client_factory: Callable[[], OpenRouterClient],
    ):
        self.retriever = retriever
        self.llm_client_factory = llm_client_factory
        self.prompt_builder = PromptBuilder()
        self.citation_validator = CitationValidator()

    async def answer(self, question: str) -> AnswerResult:
        retrieved_passages = self.retriever.retrieve(question)
        if not retrieved_passages:
            return AnswerResult(answer=INSUFFICIENT_EVIDENCE_ANSWER)

        messages = self.prompt_builder.build(question, retrieved_passages)
        client = self.llm_client_factory()
        chunks = [chunk async for chunk in client.stream(messages)]
        answer = "".join(chunks).strip()
        if not answer:
            raise RuntimeError("OpenRouter returned no text.")
        if answer.casefold() == INSUFFICIENT_EVIDENCE_ANSWER.casefold():
            return AnswerResult(answer=INSUFFICIENT_EVIDENCE_ANSWER)

        citations = self.citation_validator.validate(answer, retrieved_passages)
        passages_by_id = {result.passage.id: result.passage for result in retrieved_passages}
        sources = []
        for passage_id in citations.valid_ids:
            passage = passages_by_id[passage_id]
            sources.append(CitedSource(id=passage.id, source=passage.source, section=passage.section))
        return AnswerResult(answer=answer, sources=sources, citations=citations)
