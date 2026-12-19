"""Tests for LangSmith tracing. No network needed: the LangSmith client is replaced by one that records the steps."""

import asyncio
from unittest.mock import MagicMock

import langsmith
import pytest

from src.config import LangSmithSettings
from src.schemas.api.ask import AskRequest
from src.services.tracing import client as tracing_module
from src.services.tracing.client import TracingClient
from src.services.tracing.tracer import RAGTracer

REQUEST = AskRequest(query="What are agents?")
CHUNK = {"arxiv_id": "2401.00001v2", "title": "A Sample Paper", "chunk_text": "Agents plan.", "score": 0.5}
METADATA = {"sources": ["https://arxiv.org/pdf/2401.00001.pdf"], "chunks_used": 1, "search_mode": "hybrid"}
USAGE = {"latency_ms": 5.0, "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}


@pytest.fixture(autouse=True)
def tracing_off_afterwards():
    """TracingClient changes settings of the whole process, so undo that after every test."""
    yield
    langsmith.configure(client=None, enabled=False, project_name=None)


@pytest.fixture
def sdk(monkeypatch):
    """Stands in for the LangSmith client, so nothing is sent."""
    fake = MagicMock()
    monkeypatch.setattr(tracing_module.langsmith, "Client", MagicMock(return_value=fake))
    return fake


@pytest.fixture
def tracing_client(sdk):
    return TracingClient(LangSmithSettings(tracing=True, api_key="test-key", project="test-project"))


def sent_steps(sdk):
    """The steps sent to LangSmith, by name: what was sent at the start, updated with what was sent at the end."""
    steps = {}
    for call in sdk.create_run.call_args_list:
        steps[call.kwargs["id"]] = dict(call.kwargs)
    for call in sdk.update_run.call_args_list:
        run_id = call.kwargs.get("run_id") or call.args[0]
        steps[run_id].update({key: value for key, value in call.kwargs.items() if value is not None})
    return {step["name"]: step for step in steps.values()}


async def run_pipeline(tracer):
    """Open every step of an uncached request, the way routers/ask.py does."""
    async with tracer.trace_request("ask", REQUEST) as run:
        async with tracer.trace_cache_lookup(REQUEST) as step:
            tracer.end_cache_lookup(step, hit=False)
        async with tracer.trace_embedding(REQUEST.query) as step:
            tracer.end_embedding(step, [0.1, 0.2, 0.3])
        async with tracer.trace_search(REQUEST, "hybrid") as step:
            tracer.end_search(step, [CHUNK])
        async with tracer.trace_generation(REQUEST, [CHUNK]) as step:
            tracer.end_generation(step, "Agents plan.", USAGE)
        tracer.end_request(run, "Agents plan.", METADATA, cache_hit=False)


# Turning tracing on and off


@pytest.mark.parametrize("options", [{"tracing": False, "api_key": "test-key"}, {"tracing": True, "api_key": ""}])
def test_tracing_is_off_without_switch_or_key(sdk, options):
    client = TracingClient(LangSmithSettings(**options))

    assert not client.enabled
    asyncio.run(run_pipeline(RAGTracer(client)))  # every step still works
    assert client.add_feedback("run-id", "user_rating", 1.0) is False
    client.shutdown()
    langsmith.Client.assert_not_called()
    assert sdk.mock_calls == []


def test_tracing_stays_off_when_the_client_cannot_be_created(monkeypatch):
    monkeypatch.setattr(tracing_module.langsmith, "Client", MagicMock(side_effect=ValueError("bad settings")))

    assert not TracingClient(LangSmithSettings(tracing=True, api_key="test-key")).enabled


# Steps of a request


def test_every_step_is_attached_to_the_request(sdk, tracing_client):
    asyncio.run(run_pipeline(RAGTracer(tracing_client)))

    steps = sent_steps(sdk)
    assert {name: step["run_type"] for name, step in steps.items()} == {
        "ask": "chain",
        "cache_lookup": "tool",
        "embed_query": "embedding",
        "search_chunks": "retriever",
        "generate_answer": "llm",
    }
    request = steps.pop("ask")
    assert request.get("parent_run_id") is None
    assert {step["parent_run_id"] for step in steps.values()} == {request["id"]}


def test_steps_record_what_they_produced(sdk, tracing_client):
    asyncio.run(run_pipeline(RAGTracer(tracing_client)))

    steps = sent_steps(sdk)
    assert steps["ask"]["inputs"]["query"] == REQUEST.query
    assert steps["ask"]["outputs"] == {"answer": "Agents plan.", **METADATA, "cache_hit": False}
    assert steps["cache_lookup"]["outputs"] == {"hit": False}
    assert steps["embed_query"]["outputs"] == {"embedded": True, "dimensions": 3}
    [document] = steps["search_chunks"]["outputs"]["documents"]
    assert document["page_content"] == "Agents plan."
    assert document["metadata"]["arxiv_id"] == "2401.00001v2"

    generation = steps["generate_answer"]
    assert REQUEST.query in generation["inputs"]["messages"][-1]["content"]
    assert generation["outputs"]["content"] == "Agents plan."
    assert generation["extra"]["metadata"]["ls_model_name"] == REQUEST.model
    assert generation["extra"]["metadata"]["usage_metadata"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
    }


@pytest.mark.parametrize("cache_hit, tag", [(True, "cache_hit"), (False, "cache_miss")])
def test_requests_are_tagged_by_cache_result(sdk, tracing_client, cache_hit, tag):
    tracer = RAGTracer(tracing_client)

    async def run():
        async with tracer.trace_request("stream", REQUEST) as run:
            tracer.end_request(run, "Agents plan.", METADATA, cache_hit=cache_hit)

    asyncio.run(run())

    assert sent_steps(sdk)["stream"]["tags"] == [tag]


def test_failed_step_is_marked_and_the_error_is_passed_on(sdk, tracing_client):
    tracer = RAGTracer(tracing_client)

    async def run():
        async with tracer.trace_search(REQUEST, "bm25"):
            raise RuntimeError("search broke")

    with pytest.raises(RuntimeError):
        asyncio.run(run())
    assert "search broke" in sent_steps(sdk)["search_chunks"]["error"]


# LangSmith problems must never reach the user


def test_feedback_is_sent(sdk, tracing_client):
    assert tracing_client.add_feedback("run-id", "user_rating", 1.0, comment="Good") is True
    sdk.create_feedback.assert_called_once_with("run-id", key="user_rating", score=1.0, comment="Good")


def test_langsmith_errors_are_not_raised(sdk, tracing_client):
    for method in (sdk.create_feedback, sdk.flush, sdk.close):
        method.side_effect = RuntimeError("LangSmith is down")

    assert tracing_client.add_feedback("run-id", "user_rating", 1.0) is False
    tracing_client.shutdown()
    sdk.close.assert_called_once()
