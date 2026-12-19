from pydantic import BaseModel

from pka.models.passage import Passage


class RetrievedPassage(BaseModel):
    score: int | float
    passage: Passage
