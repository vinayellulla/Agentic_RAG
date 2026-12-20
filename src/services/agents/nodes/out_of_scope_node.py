from typing import Any, Dict

from src.services.agents.state import AgentState

OUT_OF_SCOPE_ANSWER = (
    "I can only help with questions about computer science, AI and machine learning research papers. "
    "Try asking about a method, a model or a research topic."
)


async def out_of_scope_step(state: AgentState) -> Dict[str, Any]:
    """Politely refuse a question that research papers cannot answer. Uses no LLM, so it is instant."""
    return {
        "answer": OUT_OF_SCOPE_ANSWER,
        "reasoning_steps": ["The question is outside the scope of the papers"],
    }
