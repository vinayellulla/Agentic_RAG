import logging
from typing import Any, Dict

from langgraph.runtime import Runtime

from src.services.agents.context import AgentContext
from src.services.agents.state import AgentState
from src.services.retrieval import find_chunks

logger = logging.getLogger(__name__)


async def retrieve_step(state: AgentState, runtime: Runtime[AgentContext]) -> Dict[str, Any]:
    """Search the papers. The chunks found replace those of an earlier search.

    :raises OpenSearchException: When the search fails. There is nothing to answer from then, so the request fails
    """
    context = runtime.context
    # Same options as the user asked for, but after a rewrite we search for the rewritten question
    request = context.request.model_copy(update={"query": state["search_query"]})
    chunks, search_mode = await find_chunks(request, context.opensearch, context.embeddings, context.tracer)

    attempt = state["retrieval_attempts"] + 1
    logger.info(f"Search {attempt}/{context.max_retrieval_attempts}: {len(chunks)} chunks, mode={search_mode}")
    
    return {
        "chunks": chunks,
        "search_mode": search_mode,
        "retrieval_attempts": attempt,
        "reasoning_steps": [f'Searched the papers for "{request.query}" and found {len(chunks)} chunk(s)'],
    }
