import logging
from typing import Any, Dict, Literal

import groq
from langgraph.runtime import Runtime

from src.services.agents.context import AgentContext
from src.services.agents.models import GradeResult
from src.services.agents.prompts import build_grade_messages
from src.services.agents.state import AgentState

logger = logging.getLogger(__name__)


async def grade_documents_step(state: AgentState, runtime: Runtime[AgentContext]) -> Dict[str, Any]:
    """Decide whether the chunks found help to answer the user's own question, not the rewritten one.

    When the LLM fails, the chunks are used anyway: the prompt for the answer also tells the model
    to say so when the excerpts do not contain enough information.
    """
    if not state["chunks"]:
        return {"relevant": False}  # the retrieve step already reported that it found 0 chunks

    llm = runtime.context.fast_llm.with_structured_output(GradeResult, method="json_schema", strict=True)
    try:
        result = await llm.ainvoke(build_grade_messages(state["query"], state["chunks"]))
    except (groq.GroqError, ValueError) as e:  # ValueError: the reply did not have the right format
        logger.warning(f"Could not grade the chunks, using them anyway: {e!r}")
        return {"relevant": True, "reasoning_steps": ["Could not check the chunks, so used them anyway"]}

    logger.info(f"Grading: relevant={result.relevant}, reason={result.reason}")
    decision = "relevant" if result.relevant else "not relevant"
    return {"relevant": result.relevant, "reasoning_steps": [f"Decided the chunks are {decision}: {result.reason}"]}


def route_after_grading(
    state: AgentState, runtime: Runtime[AgentContext]
) -> Literal["generate_answer", "rewrite_query"]:
    """The name of the next step. This is what stops the agent from searching forever.

    When no attempts are left, generate_answer tells the user that nothing was found.
    """
    if state["relevant"] or state["retrieval_attempts"] >= runtime.context.max_retrieval_attempts:
        return "generate_answer"
    return "rewrite_query"
