import logging
from typing import Any, Dict, Literal

import groq
from langgraph.runtime import Runtime

from src.services.agents.context import AgentContext
from src.services.agents.models import GuardrailResult
from src.services.agents.prompts import build_guardrail_messages
from src.services.agents.state import AgentState

logger = logging.getLogger(__name__)


async def guardrail_step(state: AgentState, runtime: Runtime[AgentContext]) -> Dict[str, Any]:
    """Decide whether research papers can answer the question.

    When the LLM fails, the question is let through: searching for nothing is better than refusing a good question.
    """
    llm = runtime.context.fast_llm.with_structured_output(GuardrailResult, method="json_schema", strict=True)
    try:
        result = await llm.ainvoke(build_guardrail_messages(state["query"]))
    except (groq.GroqError, ValueError) as e:  # ValueError: the reply did not have the right format
        logger.warning(f"Could not check the question, letting it through: {e!r}")
        return {"in_scope": True, "reasoning_steps": ["Could not check the question, so continued with the search"]}

    logger.info(f"Guardrail: in_scope={result.in_scope}, reason={result.reason}")
    decision = "in scope" if result.in_scope else "out of scope"
    return {"in_scope": result.in_scope, "reasoning_steps": [f"Decided the question is {decision}: {result.reason}"]}


def route_after_guardrail(state: AgentState) -> Literal["retrieve", "out_of_scope"]:
    """The name of the next step."""
    return "retrieve" if state["in_scope"] else "out_of_scope"



