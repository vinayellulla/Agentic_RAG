from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ArxivPaper(BaseModel):
    """What the arXiv client returns. The date is still the raw ISO string from arXiv."""

    arxiv_id: str = Field(..., description="arXiv paper ID")
    title: str = Field(..., description="Paper title")
    authors: list[str] = Field(..., description="List of author names")
    abstract: str = Field(..., description="Paper abstract")
    categories: list[str] = Field(..., description="Paper categories")
    published_date: str = Field(..., description="Date published on arXiv (ISO format string)")
    pdf_url: str = Field(..., description="URL to PDF")


class PaperBase(BaseModel):
    """Core metadata shared by the create and response schemas."""

    arxiv_id: str = Field(..., description="arXiv paper ID")
    title: str = Field(..., description="Paper title")
    authors: list[str] = Field(..., description="List of author names")
    abstract: str = Field(..., description="Paper abstract")
    categories: list[str] = Field(..., description="Paper categories")
    published_date: datetime = Field(..., description="Date published on arXiv")
    pdf_url: str = Field(..., description="URL to PDF")


class PaperCreate(PaperBase):
    """What we save to the database; parsed-PDF fields are filled in later."""

    raw_text: str | None = Field(None, description="Full raw text extracted from PDF")
    sections: list[dict[str, Any]] | None = Field(None, description="Sections with titles and content")
    references: list[dict[str, Any]] | None = Field(None, description="References, if extracted")

    parser_used: str | None = Field(None, description="Which parser was used")
    parser_metadata: dict[str, Any] | None = Field(None, description="Additional parser metadata")
    pdf_processed: bool = Field(False, description="Whether the PDF was successfully processed")
    pdf_processing_date: datetime | None = Field(None, description="When the PDF was processed")


class PaperResponse(PaperBase):
    """What the API returns for a paper."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID

    raw_text: str | None = None
    sections: list[dict[str, Any]] | None = None
    references: list[dict[str, Any]] | None = None

    parser_used: str | None = None
    parser_metadata: dict[str, Any] | None = None
    pdf_processed: bool = False
    pdf_processing_date: datetime | None = None

    created_at: datetime
    updated_at: datetime


class PaperSearchResponse(BaseModel):
    papers: list[PaperResponse]
    total: int

    