import logging
from typing import Any, Dict, Optional

from langchain_groq import ChatGroq

from src.config import Settings, get_settings
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.groq.client import GroqClient
from src.services.opensearch.client import OpenSearchClient
from src.services.tracing.client import TracingClient
from src.services.tracing.tracer import RAGTracer

logger = logging.getLogger(__name__)


def make_fast_llm(settings: Settings) -> ChatGroq:
    """Create the small model for the agent's decisions: guardrail, grading and rewriting."""
    model = settings.agent.fast_model
    options: Dict[str, Any] = {}
    if model.startswith("openai/gpt-oss"):
        options["reasoning_effort"] = "low"  # think briefly. Other models may reject this option
    return ChatGroq(
        model=model,
        api_key=settings.groq.api_key,
        temperature=0,  # the same question should get the same decision
        max_tokens=settings.groq.max_tokens,
        timeout=settings.groq.timeout_seconds,
        max_retries=1,
        **options,
    )


def make_agentic_rag_service(
    opensearch: OpenSearchClient,
    embeddings: Optional[JinaEmbeddingsClient],
    groq: Optional[GroqClient],
    tracing_client: TracingClient,
    settings: Optional[Settings] = None,
) -> Optional[AgenticRAGService]:
    """Create the agent from the clients the app already has.

    :param embeddings: None when JINA_API_KEY is not set: search then uses keywords only
    :param groq: None when GROQ_API_KEY is not set
    :returns: The service, or None when there is no Groq client: the agent cannot work without an LLM
    """
    if groq is None:
        logger.warning("GROQ_API_KEY is not set, the agent is unavailable")
        return None

    settings = settings or get_settings()
    return AgenticRAGService(
        opensearch=opensearch,
        embeddings=embeddings,
        groq=groq,
        fast_llm=make_fast_llm(settings),
        tracer=RAGTracer(tracing_client),
        max_retrieval_attempts=settings.agent.max_retrieval_attempts,
    )
