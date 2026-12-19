import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from opensearchpy.exceptions import OpenSearchException

from src.dependencies import CacheDep, EmbeddingsDep, GroqDep, OpenSearchDep, TracerDep
from src.exceptions import GroqException, GroqRateLimitError, GroqTimeoutError
from src.schemas.api.ask import AskRequest, AskResponse
from src.services.embeddings.jina_client import embed_query_or_none
from src.services.groq.client import build_sources
from src.services.tracing.tracer import RAGTracer

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ask"])

NO_RESULTS_ANSWER = "I couldn't find any relevant information in the papers to answer your question."


@router.post("/ask")
async def ask(
    request: AskRequest,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    groq: GroqDep,
    cache: CacheDep,
    tracer: TracerDep,
) -> AskResponse:
    """Answer a question from the stored papers. Repeated questions are answered from the cache."""
    _require_groq(groq)
    try:
        async with tracer.trace_request("ask", request) as run:
            cached = await _find_cached(request, cache, tracer)
            if cached:
                tracer.end_request(run, cached.answer, _metadata(cached), cache_hit=True)
                return cached

            chunks, search_mode = await _find_chunks(request, opensearch, embeddings, tracer)

            answer = NO_RESULTS_ANSWER
            if chunks:
                async with tracer.trace_generation(request, chunks) as generation:
                    result = await groq.generate_rag_answer(request.query, chunks, request.model)
                    answer = result["answer"]
                    tracer.end_generation(generation, answer, result["usage_metadata"])

            response = AskResponse(
                query=request.query,
                answer=answer,
                sources=build_sources(chunks),
                chunks_used=len(chunks),
                search_mode=search_mode,
            )
            await _save_in_cache(request, response, cache)
            tracer.end_request(run, answer, _metadata(response), cache_hit=False)
            return response
    except (GroqException, OpenSearchException) as e:
        logger.exception("Could not answer the question")
        status_code, message = _describe_error(e)
        raise HTTPException(status_code=status_code, detail=message) from e


@router.post("/stream")
async def stream(
    request: AskRequest,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    groq: GroqDep,
    cache: CacheDep,
    tracer: TracerDep,
) -> StreamingResponse:
    """Answer a question from the stored papers, sending the text while it is being written.

    Sends server-sent events, each with one JSON object:
    1. {"sources", "chunks_used", "search_mode"}
    2. {"chunk"} for every piece of text (one single chunk when the answer comes from the cache)
    3. {"answer", "done": true} with the full text, or {"error"} if something went wrong
    """
    _require_groq(groq)
    return StreamingResponse(
        _stream_events(request, opensearch, embeddings, groq, cache, tracer),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


async def _stream_events(
    request: AskRequest,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    groq: GroqDep,
    cache: CacheDep,
    tracer: RAGTracer,
) -> AsyncIterator[str]:
    try:
        async with tracer.trace_request("stream", request) as run:
            cached = await _find_cached(request, cache, tracer)
            if cached:
                metadata = _metadata(cached)
                yield _event(metadata)
                yield _event({"chunk": cached.answer})
                tracer.end_request(run, cached.answer, metadata, cache_hit=True)
                yield _event({"answer": cached.answer, "done": True})
                return

            chunks, search_mode = await _find_chunks(request, opensearch, embeddings, tracer)
            metadata = {"sources": build_sources(chunks), "chunks_used": len(chunks), "search_mode": search_mode}
            yield _event(metadata)

            answer = ""
            if chunks:
                async with tracer.trace_generation(request, chunks) as generation:
                    async for piece in groq.generate_rag_answer_stream(request.query, chunks, request.model):
                        if piece["done"]:
                            tracer.end_generation(generation, answer, piece["usage_metadata"])
                        else:
                            answer += piece["response"]
                            yield _event({"chunk": piece["response"]})
                if not answer:
                    raise GroqException("Groq returned an empty answer")
            else:
                answer = NO_RESULTS_ANSWER
                yield _event({"chunk": answer})

            # Only reached when the whole answer was sent: a stopped stream is never cached
            await _save_in_cache(request, AskResponse(query=request.query, answer=answer, **metadata), cache)
            tracer.end_request(run, answer, metadata, cache_hit=False)
            yield _event({"answer": answer, "done": True})
    except (GroqException, OpenSearchException) as e:
        # The response has already started, so it is too late for an error status code
        logger.exception("Could not answer the question")
        yield _event({"error": _describe_error(e)[1]})


async def _find_cached(request: AskRequest, cache: CacheDep, tracer: RAGTracer) -> Optional[AskResponse]:
    """The saved answer to exactly this request, or None. Without a cache there is no lookup and no trace step."""
    if cache is None:
        return None
    async with tracer.trace_cache_lookup(request) as run:
        cached = await cache.find_cached_response(request)
        tracer.end_cache_lookup(run, hit=cached is not None)
    if cached is None:
        return None
    # The saved question may differ in spaces or upper/lower case: answer with the question as asked now
    return cached.model_copy(update={"query": request.query})


async def _save_in_cache(request: AskRequest, response: AskResponse, cache: CacheDep) -> None:
    """Save the answer for next time. Not when nothing was found: the paper may be indexed soon."""
    if cache is not None and response.chunks_used > 0:
        await cache.store_response(request, response)


async def _find_chunks(
    request: AskRequest, opensearch: OpenSearchDep, embeddings: EmbeddingsDep, tracer: RAGTracer
) -> Tuple[List[Dict[str, Any]], str]:
    """Find the chunks that match the question best.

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


def _metadata(response: AskResponse) -> Dict[str, Any]:
    """How the answer was found, as sent in the first /stream event and recorded in the trace."""
    return {"sources": response.sources, "chunks_used": response.chunks_used, "search_mode": response.search_mode}


def _require_groq(groq: GroqDep) -> None:
    if groq is None:
        raise HTTPException(status_code=503, detail="Answers are unavailable: GROQ_API_KEY is not set")


def _describe_error(error: Exception) -> Tuple[int, str]:
    """Status code and message for the user. Details stay in the log."""
    if isinstance(error, GroqRateLimitError):
        return 429, "Rate limit of the language model reached, try again in a minute"
    if isinstance(error, GroqTimeoutError):
        return 504, "The language model took too long to answer"
    if isinstance(error, GroqException):
        return 503, "The language model is currently unavailable"
    return 503, "Search is currently unavailable"


def _event(data: Dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"
