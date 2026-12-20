from pydantic import BaseModel, Field


class GuardrailResult(BaseModel):
    """Is the question something research papers can answer?"""

    in_scope: bool = Field(description="True if the question is about CS, AI or ML research")
    reason: str = Field(description="Brief reason for the decision")


class GradeResult(BaseModel):
    """Do the chunks found help to answer the question?"""

    relevant: bool = Field(description="True if the excerpts help to answer the question")
    reason: str = Field(description="Brief reason for the decision")


class RewrittenQuery(BaseModel):
    """A better search query for the same question."""

    query: str = Field(min_length=1, description="The improved search query")
