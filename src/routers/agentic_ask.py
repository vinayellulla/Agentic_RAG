import logging

from fastapi import APIRouter, HTTPException
from opensearchpy.exceptions import OpenSearchException

from src.dependencies import AgenticRAGDep
from src.exceptions import GroqException
from src.routers.ask import describe_error
from src.schemas.api.ask import AgenticAskResponse, AskRequest

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ask"])


@router.post("/ask-agentic")
async def ask_agentic(request: AskRequest, agent: AgenticRAGDep) -> AgenticAskResponse:
    """Answer a question with the agent. Slower than /ask, but it checks its own work:

    1. Questions that research papers cannot answer are refused without a search
    2. The chunks found are checked. If they do not help, the question is rewritten and searched again
    3. "reasoning_steps" in the response shows what the agent did

    Answers are not cached.
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Answers are unavailable: GROQ_API_KEY is not set")
    try:
        return await agent.ask(request)
    except (GroqException, OpenSearchException) as e:
        logger.exception("The agent could not answer the question")
        status_code, message = describe_error(e)
        raise HTTPException(status_code=status_code, detail=message) from e
