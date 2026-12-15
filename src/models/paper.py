import uuid

from sqlalchemy import Boolean, Column, DateTime, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID

from src.db.interfaces.postgresql import Base


class Paper(Base):
    # Column(...) style on purpose: the Airflow image runs SQLAlchemy 1.4, which has no Mapped/mapped_column.
    __tablename__ = "papers"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    arxiv_id = Column(String(50), unique=True, nullable=False, index=True)
    title = Column(Text, nullable=False)
    authors = Column(JSONB, nullable=False)
    abstract = Column(Text, nullable=False)
    categories = Column(JSONB, nullable=False)
    published_date = Column(DateTime(timezone=True), nullable=False)
    pdf_url = Column(String(500), nullable=False)

    # PDF parsing results (empty until the PDF is processed)
    raw_text = Column(Text, nullable=True)
    sections = Column(JSONB, nullable=True)
    references = Column(JSONB, nullable=True)
    parser_used = Column(String(50), nullable=True)
    parser_metadata = Column(JSONB, nullable=True)
    pdf_processed = Column(Boolean, default=False, nullable=False)
    pdf_processing_date = Column(DateTime(timezone=True), nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
