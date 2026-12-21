from typing import Optional

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.schemas.api.ask import AgenticAskResponse, AskRequest
from src.services.agents.context import AgentContext
from src.services.agents.nodes import (
    generate_answer_step,
    grade_documents_step,
    guardrail_step,
    out_of_scope_step,
    retrieve_step,
    rewrite_query_step,
    route_after_grading,
    route_after_guardrail,
)

from src.services.agents.state import AgentState
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.groq.client import GroqClient, build_sources
from src.services.opensearch.client import OpenSearchClient
from src.services.tracing.tracer import RAGTracer


def build_graph() -> CompiledStateGraph:
    """Connect the steps of the agent:

    guardrail ── out of scope ──→ out_of_scope → END
        └─ in scope → retrieve → grade_documents ── relevant, or no attempts left ──→ generate_answer → END
                          ↑             └─ not relevant → rewrite_query ─┐
                          └──────────────────────────────────────────────┘
    """
    graph = StateGraph(AgentState, context_schema=AgentContext)

    # The route_* functions return these names
    graph.add_node("guardrail", guardrail_step)
    graph.add_node("out_of_scope", out_of_scope_step)
    graph.add_node("retrieve", retrieve_step)
    graph.add_node("grade_documents", grade_documents_step)
    graph.add_node("rewrite_query", rewrite_query_step)
    graph.add_node("generate_answer", generate_answer_step)

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", route_after_guardrail)
    graph.add_edge("out_of_scope", END)
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges("grade_documents", route_after_grading)
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate_answer", END)

    return graph.compile()


class AgenticRAGService:
    """Answers questions with the agent. Create it once: it keeps nothing between questions."""

    def __init__(
        self,
        opensearch: OpenSearchClient,
        embeddings: Optional[JinaEmbeddingsClient],
        groq: GroqClient,
        fast_llm: BaseChatModel,
        tracer: RAGTracer,
        max_retrieval_attempts: int,
    ):
        """
        :param embeddings: None when JINA_API_KEY is not set: search then uses keywords only
        :param groq: Writes the answer
        :param fast_llm: Small model for the decisions: guardrail, grading and rewriting
        :param max_retrieval_attempts: Searches per question, including the first
        """
        self.opensearch = opensearch
        self.embeddings = embeddings
        self.groq = groq
        self.fast_llm = fast_llm
        self.tracer = tracer
        self.max_retrieval_attempts = max_retrieval_attempts
        self.graph = build_graph()

    async def ask(self, request: AskRequest) -> AgenticAskResponse:
        """Answer a question. "search_mode" is "none" when the question was refused without a search.

        :raises GroqException: When the answer cannot be written
        :raises OpenSearchException: When the search fails
        """
        async with self.tracer.trace_request("ask-agentic", request) as run:
            result = await self.run(request)
            response = AgenticAskResponse(
                query=request.query,
                answer=result["answer"],
                sources=build_sources(result["chunks"]),
                chunks_used=len(result["chunks"]),
                search_mode=result["search_mode"],
                reasoning_steps=result["reasoning_steps"],
                retrieval_attempts=result["retrieval_attempts"],
                trace_id=str(run.id) if self.tracer.tracing_client.enabled else None,
            )
            run.end(outputs=response.model_dump(exclude={"query", "trace_id"}))
        return response

    async def run(self, request: AskRequest) -> AgentState:
        """Run the agent and return its final state. Unlike ask(), this keeps the text of the chunks (the evals need it).

        :raises GroqException: When the answer cannot be written
        :raises OpenSearchException: When the search fails
        """
        state: AgentState = {
            "query": request.query,
            "search_query": request.query,
            "in_scope": True,
            "chunks": [],
            "search_mode": "none",
            "relevant": False,
            "retrieval_attempts": 0,
            "answer": "",
            "reasoning_steps": [],
        }
        context = AgentContext(
            request=request,
            opensearch=self.opensearch,
            embeddings=self.embeddings,
            groq=self.groq,
            fast_llm=self.fast_llm,
            tracer=self.tracer,
            max_retrieval_attempts=self.max_retrieval_attempts,
        )
        # LangGraph stops a graph after a fixed number of steps. Every search takes 3 (retrieve, grade, rewrite),
        # so raise the limit along with the attempts. The rest is for the guardrail and the answer, with some to spare
        config = {"recursion_limit": 3 * self.max_retrieval_attempts + 5}
        return await self.graph.ainvoke(state, config=config, context=context)
