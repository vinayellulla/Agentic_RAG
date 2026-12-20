"""Tests for the /ask-agentic endpoint. The agent itself is faked here, see test_agentic_rag.py for its tests."""

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError

from src.exceptions import GroqException, GroqRateLimitError, GroqTimeoutError
from src.routers import agentic_ask
from src.schemas.api.ask import AgenticAskResponse, AskRequest

URL = "/api/v1/ask-agentic"
RESPONSE = AgenticAskResponse(
    query="What are agents?",
    answer="Agents plan.",
    sources=["https://arxiv.org/pdf/2401.00001.pdf"],
    chunks_used=1,
    search_mode="hybrid",
    reasoning_steps=["Searched the papers"],
    retrieval_attempts=1,
)


@pytest.fixture
def agent():
    return AsyncMock(ask=AsyncMock(return_value=RESPONSE))


@pytest.fixture
def api(agent):
    app = FastAPI()
    app.state.agentic_rag_service = agent
    app.include_router(agentic_ask.router, prefix="/api/v1")
    return TestClient(app)


def test_returns_the_answer_and_passes_on_every_option(api, agent):
    body = {"query": "What are agents?", "top_k": 5, "use_hybrid": False, "model": "my-model", "categories": ["cs.AI"]}

    response = api.post(URL, json=body)

    assert response.status_code == 200
    assert response.json() == RESPONSE.model_dump()
    agent.ask.assert_awaited_once_with(AskRequest(**body))


@pytest.mark.parametrize(
    "error, status_code",
    [
        (GroqRateLimitError("secret detail"), 429),
        (GroqTimeoutError("secret detail"), 504),
        (GroqException("secret detail"), 503),
        (OpenSearchConnectionError("N/A", "secret detail", None), 503),
    ],
)
def test_errors_get_a_status_code_and_hide_the_details(api, agent, error, status_code):
    agent.ask.side_effect = error

    response = api.post(URL, json={"query": "What are agents?"})

    assert response.status_code == status_code
    assert "secret detail" not in response.text


def test_returns_503_without_an_agent(api):
    api.app.state.agentic_rag_service = None

    response = api.post(URL, json={"query": "What are agents?"})

    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_wrong_requests_do_not_reach_the_agent(api, agent):
    assert api.post(URL, json={"query": ""}).status_code == 422
    assert api.post(URL, json={"query": "What are agents?", "top_k": 99}).status_code == 422
    agent.ask.assert_not_called()
