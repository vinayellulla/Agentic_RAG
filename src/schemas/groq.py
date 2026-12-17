from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field


class RAGResponse(BaseModel):
    """Answer format the LLM must follow when structured output is on."""

    # Groq's strict mode requires a schema that allows no other fields
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., description="Answer based on the paper excerpts")
    confidence: Literal["high", "medium", "low"] = Field(..., description="How well the excerpts support the answer")
    citations: List[str] = Field(..., description="arXiv IDs of the papers used in the answer")
