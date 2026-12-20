import logging
from typing import Any, Dict

import groq
from langgraph.runtime import Runtime

from src.services.agents.context import AgentContext
from src.services.agents.models import RewrittenQuery
from src.services.agents.prompts import build_rewrite_messages
from src.services.agents.state import AgentState

logger = logging.getLogger(__name__)


async def rewrite_query_step(state: AgentState, runtime: Runtime[AgentContext]) -> Dict[str, Any]:
    """Write a better search query for the next search. The user's own question is not changed.

    When the LLM fails, the next search uses the same query again.
    """
    llm = runtime.context.fast_llm.with_structured_output(RewrittenQuery, method="json_schema", strict=True)
    try:
        result = await llm.ainvoke(build_rewrite_messages(state["query"]))
    except (groq.GroqError, ValueError) as e:  # ValueError: the reply did not have the right format
        logger.warning(f"Could not rewrite the question, searching for the same again: {e!r}")
        return {"reasoning_steps": ["Could not rewrite the question, so searched for the same again"]}

    logger.info(f"Rewrote the question: {state['query']!r} -> {result.query!r}")
    return {"search_query": result.query, "reasoning_steps": [f'Rewrote the question as "{result.query}"']}
