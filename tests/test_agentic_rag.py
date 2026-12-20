"""Tests for the agent: its steps, the order it takes them in, and its factory. No network needed: the LLMs and search are faked."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
import langsmith
import pytest
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError

from src.config import AgentSettings, GroqSettings, LangSmithSettings
from src.exceptions import GroqException
from src.schemas.api.ask import AskRequest
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.agents.factory import make_agentic_rag_service, make_fast_llm
from src.services.agents.models import GradeResult, GuardrailResult, RewrittenQuery
from src.services.agents.nodes.out_of_scope_node import OUT_OF_SCOPE_ANSWER
from src.services.retrieval import NO_RESULTS_ANSWER
from src.services.tracing import client as tracing_module
from src.services.tracing.client import TracingClient
from src.services.tracing.tracer import RAGTracer

QUESTION = "What are agents?"
GROQ_DOWN = groq.APIConnectionError(request=httpx.Request("POST", "https://groq.invalid"))
WRONG_FORMAT = ValueError("not the right format")


class FakeFastLLM:
    """Makes the agent's decisions. Every reply can also be an exception, which is then raised."""

    def __init__(self):
        self.in_scope = True
        self.grades = [True]  # one for every search. The last one is repeated
        self.rewritten = "autonomous agents"
        self.calls = []  # (class of the reply, text sent by the user)

    def with_structured_output(self, schema, **kwargs):
        async def ainvoke(messages):
            self.calls.append((schema, messages[-1]["content"]))
            return self._reply(schema)

        return SimpleNamespace(ainvoke=ainvoke)

    def asked_for(self, schema):
        """The texts sent to get this kind of reply."""
        return [text for called, text in self.calls if called is schema]

    def _reply(self, schema):
        if schema is GuardrailResult:
            value, field = self.in_scope, "in_scope"
        elif schema is GradeResult:
            value, field = self.grades.pop(0) if len(self.grades) > 1 else self.grades[0], "relevant"
        else:
            value, field = self.rewritten, "query"
        if isinstance(value, Exception):
            raise value
        return schema(**{field: value}) if schema is RewrittenQuery else schema(**{field: value, "reason": "because"})


class FakeGroq:
    """Writes the answer. Set `fail` to raise an error instead."""

    def __init__(self):
        self.calls = []
        self.fail = False

    async def generate_rag_answer(self, query, chunks, model=None):
        self.calls.append((query, chunks, model))
        if self.fail:
            raise GroqException("Groq failed")
        return {"answer": "Agents plan.", "usage_metadata": {}}


def make_hits(query):
    """Two chunks of one paper, named after the query, to see which search they come from."""
    return [{"arxiv_id": "2401.00001v2", "title": query, "chunk_text": f"Text {i}", "score": 0.5} for i in range(2)]


@pytest.fixture
def llm():
    return FakeFastLLM()


@pytest.fixture
def groq_client():
    return FakeGroq()


@pytest.fixture
def opensearch():
    client = MagicMock()
    client.search_unified.side_effect = lambda query, **options: {"hits": make_hits(query)}
    return client


@pytest.fixture
def make_service(llm, groq_client, opensearch):
    def make(max_retrieval_attempts=2, tracing_client=None):
        tracing_client = tracing_client or TracingClient(LangSmithSettings(tracing=False))
        return AgenticRAGService(opensearch, None, groq_client, llm, RAGTracer(tracing_client), max_retrieval_attempts)

    return make


def ask(service, **options):
    return asyncio.run(service.ask(AskRequest(**{"query": QUESTION, **options})))


def searched_for(opensearch):
    return [call.kwargs["query"] for call in opensearch.search_unified.call_args_list]


# The paths through the graph


def test_answers_from_relevant_chunks(make_service, opensearch, groq_client):
    response = ask(make_service())

    assert response.answer == "Agents plan."
    assert response.sources == ["https://arxiv.org/pdf/2401.00001.pdf"]
    assert (response.chunks_used, response.search_mode, response.retrieval_attempts) == (2, "bm25", 1)
    assert len(response.reasoning_steps) == 4  # guardrail, search, grading, answer
    assert response.trace_id is None
    assert searched_for(opensearch) == [QUESTION]


def test_refuses_a_question_out_of_scope_without_searching(make_service, llm, opensearch, groq_client):
    llm.in_scope = False

    response = ask(make_service())

    assert response.answer == OUT_OF_SCOPE_ANSWER
    assert (response.sources, response.search_mode, response.retrieval_attempts) == ([], "none", 0)
    opensearch.search_unified.assert_not_called()
    assert groq_client.calls == []


def test_rewrites_the_question_and_searches_again(make_service, llm, opensearch, groq_client):
    llm.grades = [False, True]

    response = ask(make_service())

    assert searched_for(opensearch) == [QUESTION, "autonomous agents"]
    assert (response.answer, response.retrieval_attempts) == ("Agents plan.", 2)
    # The answer is for the user's own question, from the chunks of the second search only
    [(query, chunks, _)] = groq_client.calls
    assert query == response.query == QUESTION
    assert chunks == make_hits("autonomous agents")
    # The chunks are also checked against the user's own question
    assert all(text.endswith(f"Question: {QUESTION}") for text in llm.asked_for(GradeResult))


@pytest.mark.parametrize("attempts", [1, 2, 12])  # 12: more steps than LangGraph allows by default
def test_stops_when_nothing_relevant_is_found(make_service, llm, opensearch, groq_client, attempts):
    llm.grades = [False]

    response = ask(make_service(max_retrieval_attempts=attempts))

    assert response.answer == NO_RESULTS_ANSWER
    assert response.retrieval_attempts == opensearch.search_unified.call_count == attempts
    assert (response.sources, response.chunks_used) == ([], 0)  # chunks that did not help are not sources
    assert groq_client.calls == []


def test_empty_search_is_not_graded(make_service, llm, opensearch):
    opensearch.search_unified.side_effect = lambda query, **options: {"hits": []}

    response = ask(make_service())

    assert response.answer == NO_RESULTS_ANSWER
    assert response.retrieval_attempts == 2
    assert llm.asked_for(GradeResult) == []


def test_request_options_are_used(make_service, llm, opensearch, groq_client):
    llm.grades = [False, True]

    ask(make_service(), top_k=5, categories=["cs.AI"], model="my-model")

    for call in opensearch.search_unified.call_args_list:  # also after rewriting
        assert (call.kwargs["size"], call.kwargs["categories"]) == (5, ["cs.AI"])
    assert groq_client.calls[0][2] == "my-model"


def test_questions_do_not_share_anything(make_service):
    service = make_service()

    assert ask(service) == ask(service)


# When something fails


@pytest.mark.parametrize("error", [GROQ_DOWN, WRONG_FORMAT])
def test_failed_decisions_do_not_stop_the_agent(make_service, llm, error):
    llm.in_scope = error
    llm.grades = [error]

    assert ask(make_service()).answer == "Agents plan."


@pytest.mark.parametrize("error", [GROQ_DOWN, WRONG_FORMAT])
def test_failed_rewrite_searches_for_the_same_again(make_service, llm, opensearch, error):
    llm.grades = [False, True]
    llm.rewritten = error

    assert ask(make_service()).answer == "Agents plan."
    assert searched_for(opensearch) == [QUESTION, QUESTION]


def test_errors_without_a_way_around_are_raised(make_service, opensearch, groq_client):
    groq_client.fail = True
    with pytest.raises(GroqException):
        ask(make_service())

    opensearch.search_unified.side_effect = OpenSearchConnectionError("N/A", "connection refused", None)
    with pytest.raises(OpenSearchConnectionError):
        ask(make_service())


# Tracing


def test_trace_id_is_the_id_of_the_whole_request(make_service, monkeypatch):
    sdk = MagicMock()
    monkeypatch.setattr(tracing_module.langsmith, "Client", MagicMock(return_value=sdk))
    try:
        response = ask(make_service(tracing_client=TracingClient(LangSmithSettings(tracing=True, api_key="test-key"))))
    finally:
        langsmith.configure(client=None, enabled=False, project_name=None)  # it is set for the whole process

    runs = [call.kwargs for call in sdk.create_run.call_args_list]
    [request] = [run for run in runs if not run.get("parent_run_id")]
    assert (request["name"], str(request["id"])) == ("ask-agentic", response.trace_id)
    assert {"guardrail", "retrieve", "search_chunks", "generate_answer"} <= {run["name"] for run in runs}


# Factory


def make_settings(**agent):
    return SimpleNamespace(agent=AgentSettings(**agent), groq=GroqSettings(api_key="test-key"))


def test_factory_uses_the_settings():
    settings = make_settings(fast_model="openai/gpt-oss-20b", max_retrieval_attempts=3)

    service = make_agentic_rag_service(MagicMock(), None, MagicMock(), MagicMock(), settings)

    assert service.max_retrieval_attempts == 3
    assert (service.fast_llm.model_name, service.fast_llm.reasoning_effort) == ("openai/gpt-oss-20b", "low")


def test_other_models_get_no_reasoning_option():
    assert make_fast_llm(make_settings(fast_model="llama-3.1-8b-instant")).reasoning_effort is None


def test_no_agent_without_groq():
    assert make_agentic_rag_service(MagicMock(), None, None, MagicMock(), make_settings()) is None
