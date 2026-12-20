from typing import Any, Dict

from langgraph.runtime import Runtime

from src.services.agents.context import AgentContext
from src.services.agents.state import AgentState
from src.services.retrieval import NO_RESULTS_ANSWER


async def generate_answer_step(state: AgentState, runtime: Runtime[AgentContext]) -> Dict[str, Any]:
    """Answer the user's question from the chunks, or say that nothing was found.

    :raises GroqException: When Groq fails. There is no answer then, so the request fails
    """
    if not state["relevant"]:
        return {
            "answer": NO_RESULTS_ANSWER,
            "chunks": [],  # not used for the answer, so they must not be listed as sources
            "reasoning_steps": [f"Found nothing relevant after {state['retrieval_attempts']} search(es)"],
        }

    context = runtime.context
    chunks = state["chunks"]
    async with context.tracer.trace_generation(context.request, chunks) as generation:
        result = await context.groq.generate_rag_answer(state["query"], chunks, context.request.model)
        context.tracer.end_generation(generation, result["answer"], result["usage_metadata"])
    return {"answer": result["answer"], "reasoning_steps": [f"Wrote the answer from {len(chunks)} chunk(s)"]}
