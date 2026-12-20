from dataclasses import dataclass
from typing import Optional

from langchain_core.language_models import BaseChatModel

from src.schemas.api.ask import AskRequest
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.groq.client import GroqClient
from src.services.opensearch.client import OpenSearchClient
from src.services.tracing.tracer import RAGTracer


@dataclass(frozen=True)
class AgentContext:
    """What the steps of the agent need but never change. Data that does change is in AgentState."""

    request: AskRequest  # the question and its options: model, top_k, use_hybrid, categories
    opensearch: OpenSearchClient
    embeddings: Optional[JinaEmbeddingsClient]  # None without JINA_API_KEY: search then uses keywords only
    groq: GroqClient  # writes the answer, with the model from the request
    fast_llm: BaseChatModel  # small model for the decisions: guardrail, grading and rewriting
    tracer: RAGTracer
    max_retrieval_attempts: int
