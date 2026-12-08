from pydantic import BaseModel

class Passage(BaseModel):
    id: str
    source: str
    section: str
    text: str