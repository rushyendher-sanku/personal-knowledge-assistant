from collections.abc import Callable, Mapping

from pka.llm.openrouter_client import OpenRouterClient
from pka.models.answer_result import AnswerResult, CitedSource
from pka.models.retrieval_request import RetrievalRequest
from pka.models.retrieved_passage import RetrievedPassage
from pka.passage_adapter import to_passage
from pka.prompt_builder import INSUFFICIENT_EVIDENCE_ANSWER, PromptBuilder
from pka.retrieval.semantic_retriever import SemanticRetriever
from pka.validator.citation_validator import CitationValidator


class Orchestrator:
    def __init__(
        self,
        retriever: SemanticRetriever,
        llm_client_factory: Callable[[], OpenRouterClient],
        *,
        source_paths: Mapping[str, str],
    ):
        self.retriever = retriever
        self.llm_client_factory = llm_client_factory
        self.source_paths = source_paths
        self.prompt_builder = PromptBuilder()
        self.citation_validator = CitationValidator()

    def retrieve_passages(self, question: RetrievalRequest | str) -> list[RetrievedPassage]:
        """Assign prompt citation IDs to the ranked semantic matches."""
        request = RetrievalRequest(query=question) if isinstance(question, str) else question
        return [
            RetrievedPassage(
                score=match.score,
                passage=to_passage(
                    match.chunk,
                    source_path=self.source_paths[match.chunk.document_id],
                    passage_id=f"P{match.rank}",
                ),
            )
            for match in self.retriever.retrieve(request)
        ]

    async def answer(self, question: RetrievalRequest | str) -> AnswerResult:
        retrieved_passages = self.retrieve_passages(question)
        if not retrieved_passages:
            return AnswerResult(answer=INSUFFICIENT_EVIDENCE_ANSWER)

        query = question if isinstance(question, str) else question.query
        messages = self.prompt_builder.build(query, retrieved_passages)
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
