from typing import Any, Dict, List, Optional, Tuple

from fastapi.concurrency import run_in_threadpool

from src.schemas.api.ask import AskRequest
from src.services.embeddings.jina_client import JinaEmbeddingsClient, embed_query_or_none
from src.services.opensearch.client import OpenSearchClient
from src.services.tracing.tracer import RAGTracer

NO_RESULTS_ANSWER = "I couldn't find any relevant information in the papers to answer your question."


async def find_chunks(
    request: AskRequest, opensearch: OpenSearchClient, embeddings: Optional[JinaEmbeddingsClient], tracer: RAGTracer
) -> Tuple[List[Dict[str, Any]], str]:
    """Find the chunks that match the question best. Used by /ask, /stream and the agent.

    :returns: The chunks, and the search mode that was really used: "hybrid" or "bm25"
    """
    query_embedding = None
    if request.use_hybrid:
        async with tracer.trace_embedding(request.query) as run:
            query_embedding = await embed_query_or_none(embeddings, request.query)
            tracer.end_embedding(run, query_embedding)
    search_mode = "hybrid" if query_embedding else "bm25"

    async with tracer.trace_search(request, search_mode) as run:
        # The OpenSearch client is blocking, so keep it off the event loop
        results = await run_in_threadpool(
            opensearch.search_unified,
            query=request.query,
            query_embedding=query_embedding,
            size=request.top_k,
            categories=request.categories,
        )
        tracer.end_search(run, results["hits"])

    return results["hits"], search_mode
