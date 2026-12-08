import json
from pathlib import Path

from pka.models.passage import Passage


class Corpus:
    def __init__(self, file_path: Path):
        self.corpus: list[Passage] = []
        self.file_path = file_path
        self._build_corpus()

    def _build_corpus(self):
        with open(self.file_path, "r") as file:
            passages = json.load(file)
            for passage in passages:
                self.corpus.append(Passage.model_validate(passage))


    def get_knowledge_base(self):
        return self.corpus.copy()