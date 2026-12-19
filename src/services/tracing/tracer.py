"""The steps of a RAG request, as they appear in LangSmith.

A request shows up as one trace with a step inside it for each part of the pipeline:

    ask / stream                (the request: question in, answer out)
    ├── cache_lookup            (was the answer already in Redis?)
    ├── embed_query             (turn the question into a vector, for hybrid search)
    ├── search_chunks           (the chunks found, shown as documents)
    └── generate_answer         (the messages sent to Groq, the answer and the token counts)

Each trace_* method returns a LangSmith `trace`, used as `async with ... as run:`. The step
starts when the block starts and ends when it ends; if the block raises, the step is
marked as failed. Steps opened inside the request block are attached to it automatically.
The end_* methods record what a step produced. When tracing is off, all of this still
works, it just sends nothing.
"""

from typing import Any, Dict, List, Optional

from langsmith import trace
from langsmith.run_trees import RunTree

from src.schemas.api.ask import AskRequest
from src.services.groq.prompts import build_messages
from src.services.tracing.client import TracingClient


class RAGTracer:
    """Ready-made LangSmith steps for the RAG pipeline in routers/ask.py."""

    def __init__(self, tracing_client: TracingClient):
        self.tracing_client = tracing_client

    def trace_request(self, name: str, request: AskRequest) -> trace:
        """The whole request. Open it first, so the other steps are attached to it.

        :param name: The endpoint, "ask" or "stream", to tell them apart in LangSmith
        """
        return self._trace(name, "chain", inputs=request.model_dump())

    def end_request(self, run: RunTree, answer: str, metadata: Dict[str, Any], cache_hit: bool) -> None:
        """Record the answer and how it was found.

        :param metadata: "sources", "chunks_used" and "search_mode"
        :param cache_hit: Whether the answer came from the cache. Also added as a tag,
            so cached and uncached requests can be filtered apart in LangSmith
        """
        run.add_tags(["cache_hit" if cache_hit else "cache_miss"])
        run.end(outputs={"answer": answer, **metadata, "cache_hit": cache_hit})

    def trace_cache_lookup(self, request: AskRequest) -> trace:
        """Looking for a saved answer to exactly this request."""
        return self._trace("cache_lookup", "tool", inputs={"query": request.query, "model": request.model})

    def end_cache_lookup(self, run: RunTree, hit: bool) -> None:
        run.end(outputs={"hit": hit})

    def trace_embedding(self, query: str) -> trace:
        """Turning the question into a vector for hybrid search."""
        return self._trace("embed_query", "embedding", inputs={"query": query})

    def end_embedding(self, run: RunTree, embedding: Optional[List[float]]) -> None:
        """Record whether it worked. Without a vector, search falls back to keywords only."""
        outputs: Dict[str, Any] = {"embedded": embedding is not None}
        if embedding is not None:
            outputs["dimensions"] = len(embedding)
        run.end(outputs=outputs)

    def trace_search(self, request: AskRequest, search_mode: str) -> trace:
        """Finding the chunks that match the question best.

        :param search_mode: "hybrid" or "bm25", the mode really used
        """
        inputs = {
            "query": request.query,
            "top_k": request.top_k,
            "categories": request.categories,
            "search_mode": search_mode,
        }
        return self._trace("search_chunks", "retriever", inputs=inputs)

    def end_search(self, run: RunTree, hits: List[Dict[str, Any]]) -> None:
        """Record the chunks found, in the format LangSmith shows as a list of documents."""
        documents = [
            {
                "type": "Document",
                "page_content": hit["chunk_text"],
                "metadata": {"arxiv_id": hit["arxiv_id"], "title": hit["title"], "score": hit["score"]},
            }
            for hit in hits
        ]
        run.end(outputs={"documents": documents})

    def trace_generation(self, request: AskRequest, chunks: List[Dict[str, Any]]) -> trace:
        """The call to Groq. The inputs are the exact messages sent, so the prompt is visible in LangSmith."""
        return self._trace(
            "generate_answer",
            "llm",
            inputs={"messages": build_messages(request.query, chunks)},
            # These names let LangSmith show the provider and model, and work out the cost
            metadata={"ls_provider": "groq", "ls_model_name": request.model},
        )

    def end_generation(self, run: RunTree, answer: str, usage: Dict[str, Any]) -> None:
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

    def _trace(self, name: str, run_type: str, **kwargs: Any) -> trace:
        # Use our client when tracing is on. When it is off, the client is None and LangSmith sends nothing
        return trace(name, run_type=run_type, client=self.tracing_client.client, **kwargs)
