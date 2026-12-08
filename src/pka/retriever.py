import re

from pka.models.passage import Passage
from pka.models.retrieved_passage import RetrievedPassage

_STOP_WORDS = frozenset({"how", "what", "does", "is", "why", "are", "was", "were"})


class LexicalRetriever:
    def __init__(self, corpus: list[Passage]):
        self.corpus = corpus

    def retrieve(self, question: str, top_k: int = 3) -> list[RetrievedPassage]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_tokens = self._tokenize(question) - _STOP_WORDS
        if not query_tokens:
            return []

        matches: list[RetrievedPassage] = []
        for passage in self.corpus:
            passage_tokens = self._tokenize(passage.text)
            score = len(query_tokens & passage_tokens)
            if score:
                matches.append(RetrievedPassage(score=score, passage=passage))

        matches.sort(key=lambda match: (-match.score, match.passage.id))
        return matches[:top_k]

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"\b\w+\b", text.lower()))
