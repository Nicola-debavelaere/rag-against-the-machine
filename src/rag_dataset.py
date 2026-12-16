from typing import List
from src.questions import AnsweredQuestion, UnansweredQuestion
from pydantic import BaseModel


class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]
