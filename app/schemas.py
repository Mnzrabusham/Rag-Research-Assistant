from pydantic import BaseModel, Field
from typing import List


class IngestRequest(BaseModel):
    doc_id: str = Field(..., description="Client-assigned identifier for this document")
    text: str = Field(..., min_length=1)


class IngestResponse(BaseModel):
    doc_id: str
    chunk_count: int


class AskRequest(BaseModel):
    doc_id: str
    question: str = Field(..., min_length=1)
    top_k: int = 3


class RetrievedChunk(BaseModel):
    chunk_id: int
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: List[RetrievedChunk]
    grounded: bool  # False if retrieval found nothing relevant
