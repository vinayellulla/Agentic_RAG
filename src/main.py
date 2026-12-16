import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from opensearchpy.exceptions import OpenSearchException

import src.models  # noqa: F401  registers Paper on Base so make_database() creates its table
from src.config import get_settings
from src.db.factory import make_database
from src.routers import hybrid_search, papers, ping, search
from src.services.arxiv.factory import make_arxiv_client
from src.services.embeddings.factory import make_embeddings_service
from src.services.opensearch.factory import make_opensearch_client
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
    app.state.opensearch_client = make_opensearch_client()
    app.state.embeddings_service = make_embeddings_service(settings)
    app.state.arxiv_client = make_arxiv_client()
    app.state.pdf_parser = make_pdf_parser_service()

    try:
        app.state.opensearch_client.create_papers_index()
        app.state.opensearch_client.setup_indices()
    except OpenSearchException:
        # Listing papers works without OpenSearch, so start anyway. /health reports the problem.
        logger.exception("OpenSearch is unavailable, search will not work")

    logger.info("API ready")
    yield

    if app.state.embeddings_service:
        await app.state.embeddings_service.close()
    app.state.opensearch_client.client.close()
    app.state.database.teardown()
    logger.info("API shutdown complete")


app = FastAPI(title="arxiv-paper-curator", lifespan=lifespan)
app.include_router(ping.router, prefix="/api/v1")
app.include_router(papers.router, prefix="/api/v1")
app.include_router(search.router, prefix="/api/v1")
app.include_router(hybrid_search.router, prefix="/api/v1")
