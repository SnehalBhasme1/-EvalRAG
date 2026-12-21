
from typing import TypedDict


class RAGState(TypedDict):

    question: str

    chunks: list

    answer: str

    citations: list

    verified: bool

    abstain: bool

    retry_count: int

    verification_error: str
