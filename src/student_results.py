from pydantic import BaseModel
from src.search_results_and_answers import MinimalSearchResults as MSR
from src.search_results_and_answers import MinimalAnswer as MA
from typing import List


class StudentSearchResults(BaseModel):
    search_results: List[MSR]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MA]
    k: int
