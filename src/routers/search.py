import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from opensearchpy.exceptions import OpenSearchException

from src.dependencies import OpenSearchDep
from src.schemas.api.search import SearchHit, SearchRequest, SearchResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/search", tags=["search"])


@router.get("")
def search_simple(request: Annotated[SearchRequest, Query()], opensearch: OpenSearchDep) -> SearchResponse:
    """Search papers from the URL, e.g. /api/v1/search?query=transformers&size=5"""
    return _search(request, opensearch)


@router.post("")
def search_advanced(request: SearchRequest, opensearch: OpenSearchDep) -> SearchResponse:
    """Search papers with a JSON body."""
    return _search(request, opensearch)


def _search(request: SearchRequest, opensearch: OpenSearchDep) -> SearchResponse:
    try:
        results = opensearch.search_papers(
            query=request.query,
            size=request.size,
            from_=request.from_,
            categories=request.categories,
            latest=request.latest_papers,
        )
    except OpenSearchException:
        logger.exception("Search failed")
        raise HTTPException(status_code=503, detail="Search is currently unavailable")

    return SearchResponse(
        query=request.query,
        total=results["total"],
        hits=[SearchHit(**hit) for hit in results["hits"]],
        size=request.size,
        from_=request.from_,
        search_mode="bm25",
    )
