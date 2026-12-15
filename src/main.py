import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from opensearchpy import OpenSearch

import src.models  # noqa: F401  registers Paper on Base so make_database() creates its table
from src.config import get_settings
from src.db.factory import make_database
from src.routers import papers, ping
from src.services.arxiv.factory import make_arxiv_client
from src.services.pdf_parser.factory import make_pdf_parser_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG API...")
    settings = get_settings()

    app.state.settings = settings
    app.state.database = make_database()  # connects and creates missing tables
    app.state.opensearch = OpenSearch(hosts=[settings.opensearch.host])
    app.state.arxiv_client = make_arxiv_client()
    app.state.pdf_parser = make_pdf_parser_service()

    logger.info("API ready")
    yield

    app.state.opensearch.close()
    app.state.database.teardown()
    logger.info("API shutdown complete")


app = FastAPI(title="arxiv-paper-curator", lifespan=lifespan)
app.include_router(ping.router, prefix="/api/v1")
app.include_router(papers.router, prefix="/api/v1")
