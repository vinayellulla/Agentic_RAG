import operator
from typing import Annotated, Any, Dict, List, TypedDict


class AgentState(TypedDict):
    """The data passed between the steps of the agent."""

    query: str  # the user's question, never changed
    search_query: str  # what we search for: the question, or its rewritten version
    in_scope: bool  # set by the guardrail step
    chunks: List[Dict[str, Any]]  # chunks from the latest search
    search_mode: str  # "hybrid" or "bm25", the mode really used
    relevant: bool  # set by the grading step
    retrieval_attempts: int
    answer: str
    reasoning_steps: Annotated[List[str], operator.add]  # each step adds to the list
