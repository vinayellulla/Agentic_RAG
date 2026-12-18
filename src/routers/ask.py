import json
import logging
from typing import Any, AsyncIterator, Dict, List, Tuple

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from langsmith import trace
from opensearchpy.exceptions import OpenSearchException

from src.dependencies import EmbeddingsDep, GroqDep, OpenSearchDep
from src.exceptions import GroqException, GroqRateLimitError, GroqTimeoutError
from src.schemas.api.ask import AskRequest, AskResponse
from src.services.embeddings.jina_client import embed_query_or_none
from src.services.groq.client import build_sources
from src.services.groq.prompts import build_messages

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ask"])

NO_RESULTS_ANSWER = "I couldn't find any relevant information in the papers to answer your question."


@router.post("/ask")
async def ask(request: AskRequest, opensearch: OpenSearchDep, embeddings: EmbeddingsDep, groq: GroqDep) -> AskResponse:
    """Answer a question from the stored papers."""
    _require_groq(groq)
    try:
        async with trace("ask", inputs=request.model_dump()) as run:
            chunks, search_mode = await _find_chunks(request, opensearch, embeddings)

            answer = NO_RESULTS_ANSWER
            if chunks:
                async with _trace_generation(request, chunks) as generation:
                    result = await groq.generate_rag_answer(request.query, chunks, request.model)
                    answer = result["answer"]
                    _end_generation(generation, answer, result["usage_metadata"])

            response = AskResponse(
                query=request.query,
                answer=answer,
                sources=build_sources(chunks),
                chunks_used=len(chunks),
                search_mode=search_mode,
            )
            run.end(outputs=response.model_dump())
            return response
    except (GroqException, OpenSearchException) as e:
        logger.exception("Could not answer the question")
        status_code, message = _describe_error(e)
        raise HTTPException(status_code=status_code, detail=message) from e


@router.post("/stream")
async def stream(
    request: AskRequest, opensearch: OpenSearchDep, embeddings: EmbeddingsDep, groq: GroqDep
) -> StreamingResponse:
    """Answer a question from the stored papers, sending the text while it is being written.

    Sends server-sent events, each with one JSON object:
    1. {"sources", "chunks_used", "search_mode"}
    2. {"chunk"} for every piece of text
    3. {"answer", "done": true} with the full text, or {"error"} if something went wrong
    """
    _require_groq(groq)
    return StreamingResponse(
        _stream_events(request, opensearch, embeddings, groq),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


async def _stream_events(
    request: AskRequest, opensearch: OpenSearchDep, embeddings: EmbeddingsDep, groq: GroqDep
) -> AsyncIterator[str]:
    try:
        async with trace("stream", inputs=request.model_dump()) as run:
            chunks, search_mode = await _find_chunks(request, opensearch, embeddings)
            metadata = {"sources": build_sources(chunks), "chunks_used": len(chunks), "search_mode": search_mode}
            yield _event(metadata)

            answer = ""
            if chunks:
                async with _trace_generation(request, chunks) as generation:
                    async for piece in groq.generate_rag_answer_stream(request.query, chunks, request.model):
                        if piece["done"]:
                            _end_generation(generation, answer, piece["usage_metadata"])
                        else:
                            answer += piece["response"]
                            yield _event({"chunk": piece["response"]})
                if not answer:
                    raise GroqException("Groq returned an empty answer")
            else:
                answer = NO_RESULTS_ANSWER
                yield _event({"chunk": answer})

            run.end(outputs={"answer": answer, **metadata})
            yield _event({"answer": answer, "done": True})
    except (GroqException, OpenSearchException) as e:
        # The response has already started, so it is too late for an error status code
        logger.exception("Could not answer the question")
        yield _event({"error": _describe_error(e)[1]})


async def _find_chunks(
    request: AskRequest, opensearch: OpenSearchDep, embeddings: EmbeddingsDep
) -> Tuple[List[Dict[str, Any]], str]:
    """Find the chunks that match the question best.

    :returns: The chunks, and the search mode that was really used: "hybrid" or "bm25"
    """
    query_embedding = None
    if request.use_hybrid:
        async with trace("embed_query", run_type="embedding", inputs={"query": request.query}) as run:
            query_embedding = await embed_query_or_none(embeddings, request.query)
            run.end(outputs={"embedded": query_embedding is not None})
    search_mode = "hybrid" if query_embedding else "bm25"

    search_inputs = {
        "query": request.query,
        "top_k": request.top_k,
        "categories": request.categories,
        "search_mode": search_mode,
    }
    
    async with trace("search_chunks", run_type="retriever", inputs=search_inputs) as run:
        # The OpenSearch client is blocking, so keep it off the event loop
        results = await run_in_threadpool(
            opensearch.search_unified,
            query=request.query,
            query_embedding=query_embedding,
            size=request.top_k,
            categories=request.categories,
        )
        # This is the format LangSmith shows as a list of documents
        documents = [
            {
                "type": "Document",
                "page_content": hit["chunk_text"],
                "metadata": {"arxiv_id": hit["arxiv_id"], "title": hit["title"], "score": hit["score"]},
            }
            for hit in results["hits"]
        ]
        run.end(outputs={"documents": documents})

    return results["hits"], search_mode


def _trace_generation(request: AskRequest, chunks: List[Dict[str, Any]]) -> trace:
    return trace(
        "generate_answer",
        run_type="llm",
        inputs={"messages": build_messages(request.query, chunks)},
        metadata={"ls_provider": "groq", "ls_model_name": request.model},
    )


def _end_generation(run: Any, answer: str, usage: Dict[str, Any]) -> None:
    """Record the answer and the token counts, using the names LangSmith expects."""
    if "total_tokens" in usage:
        run.set(
            usage_metadata={
                "input_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"],
                "total_tokens": usage["total_tokens"],
            }
        )
    run.end(outputs={"role": "assistant", "content": answer})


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
