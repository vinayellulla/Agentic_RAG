from typing import Annotated, Generator, Optional

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from src.config import Settings
from src.db.interfaces.base import BaseDatabase
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.arxiv.client import ArxivClient
from src.services.cache.client import CacheClient
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.groq.client import GroqClient
from src.services.opensearch.client import OpenSearchClient
from src.services.pdf_parser.parser import PDFParserService
from src.services.tracing.client import TracingClient
from src.services.tracing.tracer import RAGTracer


def get_request_settings(request: Request) -> Settings:
    """Get settings from the request state."""
    return request.app.state.settings


def get_database(request: Request) -> BaseDatabase:
    """Get database from the request state."""
    return request.app.state.database


def get_db_session(database: Annotated[BaseDatabase, Depends(get_database)]) -> Generator[Session, None, None]:
    """Get database session dependency."""
    with database.get_session() as session:
        yield session


def get_opensearch_client(request: Request) -> OpenSearchClient:
    """Get OpenSearch client from the request state."""
    return request.app.state.opensearch_client


def get_embeddings_service(request: Request) -> Optional[JinaEmbeddingsClient]:
    """Get embeddings client from the request state. None when JINA_API_KEY is not set."""
    return request.app.state.embeddings_service


def get_groq_client(request: Request) -> Optional[GroqClient]:
    """Get Groq client from the request state. None when GROQ_API_KEY is not set."""
    return request.app.state.groq_client


def get_tracing_client(request: Request) -> TracingClient:
    """Get the tracing client from the request state. It does nothing when LangSmith tracing is off."""
    return request.app.state.tracing_client


def get_rag_tracer(tracing_client: Annotated[TracingClient, Depends(get_tracing_client)]) -> RAGTracer:
    """Get the tracer with one LangSmith step per part of the RAG pipeline."""
    return RAGTracer(tracing_client)


def get_cache_client(request: Request) -> Optional[CacheClient]:
    """Get the answer cache from the request state. None when Redis is unavailable."""
    # getattr: also None when the app was started without creating a cache at all
    return getattr(request.app.state, "cache_client", None)


def get_agentic_rag_service(request: Request) -> Optional[AgenticRAGService]:
    """Get the agent from the request state. None when GROQ_API_KEY is not set."""
    return request.app.state.agentic_rag_service


def get_arxiv_client(request: Request) -> ArxivClient:
    """Get arXiv client from the request state."""
    return request.app.state.arxiv_client


def get_pdf_parser(request: Request) -> PDFParserService:
    """Get PDF parser service from the request state."""
    return request.app.state.pdf_parser


# Dependency annotations
SettingsDep = Annotated[Settings, Depends(get_request_settings)]
DatabaseDep = Annotated[BaseDatabase, Depends(get_database)]
SessionDep = Annotated[Session, Depends(get_db_session)]
OpenSearchDep = Annotated[OpenSearchClient, Depends(get_opensearch_client)]
EmbeddingsDep = Annotated[Optional[JinaEmbeddingsClient], Depends(get_embeddings_service)]
GroqDep = Annotated[Optional[GroqClient], Depends(get_groq_client)]
TracingDep = Annotated[TracingClient, Depends(get_tracing_client)]
TracerDep = Annotated[RAGTracer, Depends(get_rag_tracer)]
CacheDep = Annotated[Optional[CacheClient], Depends(get_cache_client)]
AgenticRAGDep = Annotated[Optional[AgenticRAGService], Depends(get_agentic_rag_service)]
ArxivDep = Annotated[ArxivClient, Depends(get_arxiv_client)]
PDFParserDep = Annotated[PDFParserService, Depends(get_pdf_parser)]
