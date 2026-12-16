import logging
from typing import List, Optional

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from opensearchpy.exceptions import OpenSearchException

from src.dependencies import EmbeddingsDep, OpenSearchDep
from src.schemas.api.search import HybridSearchRequest, SearchHit, SearchResponse
from src.services.embeddings.jina_client import EmbeddingsError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/hybrid-search", tags=["hybrid-search"])


@router.post("/")
async def hybrid_search(request: HybridSearchRequest, opensearch: OpenSearchDep, embeddings: EmbeddingsDep) -> SearchResponse:
    """Search chunks of papers by keyword and by meaning.

    Uses keywords only ("search_mode": "bm25") when use_hybrid is false, when sorting by date,
    or when the query could not be embedded.
    """
    query_embedding = None
    if request.use_hybrid and not request.latest_papers:
        query_embedding = await _embed_query(request.query, embeddings)

    try:
        # The OpenSearch client is blocking, so keep it off the event loop
        results = await run_in_threadpool(
            opensearch.search_unified,
            query=request.query,
            query_embedding=query_embedding,
            size=request.size,
            from_=request.from_,
            categories=request.categories,
            latest=request.latest_papers,
            min_score=request.min_score,
        )
    except OpenSearchException:
        logger.exception("Search failed")
        raise HTTPException(status_code=503, detail="Search is currently unavailable")

    return SearchResponse(
        query=request.query,
        total=results["total"],
        hits=[SearchHit(**hit, section_name=hit.get("section_title")) for hit in results["hits"]],
        size=request.size,
        from_=request.from_,
        search_mode="hybrid" if query_embedding else "bm25",
    )


async def _embed_query(query: str, embeddings: EmbeddingsDep) -> Optional[List[float]]:
    if embeddings is None:
        logger.warning("JINA_API_KEY is not set, using keyword search only")
        return None
    try:
        return await embeddings.embed_query(query)
    except (httpx.HTTPError, EmbeddingsError) as e:
        logger.warning(f"Could not embed the query, using keyword search only: {e!r}")
        return None
