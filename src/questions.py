from pydantic import BaseModel, Field
from src.minimal_source import MinimalSource
from typing import List
import uuid


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str

# # 1. Generate a random UUID (Version 4)
# my_uuid = uuid.uuid4()
# print(f"UUID Object: {my_uuid}")
# print(f"Type: {type(my_uuid)}")

# # 2. Convert to a standard 36-character string
# uuid_string = str(my_uuid)
# print(f"String format: {uuid_string}")
# # Example output: '16fd2706-8baf-433b-82eb-8c7fada847da'

# # 3. Get a raw 32-character hex string (without hyphens)
# pure_hex = my_uuid.hex
# print(f"Hex format: {pure_hex}")
