"""Tests for the answer cache, alone and inside /ask and /stream. No network needed: Redis, search and Groq are faked."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import redis.asyncio as redis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config import LangSmithSettings, RedisSettings
from src.exceptions import GroqException
from src.routers import ask
from src.schemas.api.ask import AskRequest, AskResponse
from src.services.cache import client as cache_module
from src.services.cache.client import PAUSE_AFTER_ERROR_SECONDS, CacheClient, make_cache_key
from src.services.cache.factory import make_cache_client
from src.services.tracing.client import TracingClient

QUESTION = {"query": "What are agents?"}
REQUEST = AskRequest(**QUESTION)
RESPONSE = AskResponse(
    query="What are agents?",
    answer="Agents plan.",
    sources=["https://arxiv.org/pdf/2401.00001.pdf"],
    chunks_used=1,
    search_mode="bm25",
)
CHUNK = {"arxiv_id": "2401.00001v2", "title": "A Sample Paper", "chunk_text": "Agents plan.", "score": 0.5}


class FakeRedis:
    """Keeps values in a dict. Set `down` to make every command fail."""

    def __init__(self):
        self.data = {}
        self.expiry = {}
        self.calls = 0
        self.down = False

    async def get(self, key):
        self._command()
        return self.data.get(key)

    async def set(self, key, value, ex=None):
        self._command()
        self.data[key] = value
        self.expiry[key] = ex

    def _command(self):
        self.calls += 1
        if self.down:
            raise redis.ConnectionError("connection refused")


class FakeGroq:
    """Always gives the same answer. Set `fail` to break off, for a stream after the first piece."""

    def __init__(self):
        self.calls = 0
        self.fail = False

    async def generate_rag_answer(self, query, chunks, model=None):
        self.calls += 1
        if self.fail:
            raise GroqException("Groq failed")
        return {"answer": "Agents plan.", "usage_metadata": {}}

    async def generate_rag_answer_stream(self, query, chunks, model=None):
        self.calls += 1
        yield {"response": "Agents ", "done": False}
        if self.fail:
            raise GroqException("Groq failed")
        yield {"response": "plan.", "done": False}
        yield {"response": "", "done": True, "usage_metadata": {}}


@pytest.fixture
def fake_redis():
    return FakeRedis()


@pytest.fixture
def cache(fake_redis):
    return CacheClient(fake_redis, RedisSettings(ttl_hours=6))


@pytest.fixture
def groq():
    return FakeGroq()


@pytest.fixture
def opensearch():
    client = MagicMock()
    client.search_unified.return_value = {"total": 1, "hits": [CHUNK]}
    return client


@pytest.fixture
def api(cache, groq, opensearch):
    app = FastAPI()
    app.state.opensearch_client = opensearch
    app.state.embeddings_service = None
    app.state.groq_client = groq
    app.state.cache_client = cache
    app.state.tracing_client = TracingClient(LangSmithSettings(tracing=False))
    app.include_router(ask.router, prefix="/api/v1")
    return TestClient(app)


def post_ask(api, **options):
    response = api.post("/api/v1/ask", json={**QUESTION, **options})
    assert response.status_code == 200
    return response.json()


def post_stream(api, **options):
    """The events sent by /stream."""
    response = api.post("/api/v1/stream", json={**QUESTION, **options})
    assert response.status_code == 200
    return [json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if line]


# Cache key


def test_key_ignores_spaces_upper_case_and_category_order():
    first = AskRequest(query="What are agents?", categories=["cs.AI", "cs.LG"])
    second = AskRequest(query="  what  ARE agents? ", categories=["cs.LG", "cs.AI"])

    assert make_cache_key(first) == make_cache_key(second)


@pytest.mark.parametrize(
    "option",
    [{"query": "What is RAG?"}, {"model": "other"}, {"top_k": 5}, {"use_hybrid": False}, {"categories": ["cs.AI"]}],
)
def test_key_depends_on_every_option(option):
    assert make_cache_key(AskRequest(**{**QUESTION, **option})) != make_cache_key(REQUEST)


# Cache client


def test_stored_answer_is_found_and_expires(cache, fake_redis):
    async def run():
        assert await cache.find_cached_response(REQUEST) is None
        assert await cache.store_response(REQUEST, RESPONSE)
        return await cache.find_cached_response(REQUEST)

    assert asyncio.run(run()) == RESPONSE
    assert fake_redis.expiry == {make_cache_key(REQUEST): 6 * 3600}


@pytest.mark.parametrize("saved", ["not json", '{"answer": "old format"}'])
def test_unreadable_answer_counts_as_missing(cache, fake_redis, saved):
    fake_redis.data[make_cache_key(REQUEST)] = saved

    assert asyncio.run(cache.find_cached_response(REQUEST)) is None


def test_cache_is_paused_after_an_error_then_tried_again(cache, fake_redis, monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(cache_module, "time", SimpleNamespace(monotonic=lambda: clock.now))

    async def run():
        fake_redis.down = True
        assert await cache.find_cached_response(REQUEST) is None
        assert fake_redis.calls == 1

        fake_redis.down = False
        assert not await cache.store_response(REQUEST, RESPONSE)
        assert await cache.find_cached_response(REQUEST) is None
        assert fake_redis.calls == 1  # Redis was left alone during the pause

        clock.now += PAUSE_AFTER_ERROR_SECONDS
        assert await cache.store_response(REQUEST, RESPONSE)
        assert await cache.find_cached_response(REQUEST) == RESPONSE

    asyncio.run(run())


def test_failed_store_is_not_raised(cache, fake_redis):
    fake_redis.down = True

    assert asyncio.run(cache.store_response(REQUEST, RESPONSE)) is False


def test_no_cache_is_created_when_redis_is_unreachable():
    # Nothing listens on port 1, so the connection is refused at once
    settings = SimpleNamespace(redis=RedisSettings(host="127.0.0.1", port=1))

    assert asyncio.run(make_cache_client(settings)) is None


# Endpoints


def test_ask_answers_a_repeated_question_from_the_cache(api, groq, opensearch):
    first = post_ask(api)
    second = post_ask(api, query="what are  AGENTS?")

    assert first == RESPONSE.model_dump()
    assert second == {**first, "query": "what are  AGENTS?"}  # the question as asked now
    assert groq.calls == 1
    assert opensearch.search_unified.call_count == 1


def test_ask_with_other_options_is_not_answered_from_the_cache(api, groq):
    post_ask(api)
    post_ask(api, top_k=5)

    assert groq.calls == 2


def test_stream_answers_a_repeated_question_from_the_cache(api, groq):
    first = post_stream(api)
    second = post_stream(api)

    metadata = {"sources": RESPONSE.sources, "chunks_used": 1, "search_mode": "bm25"}
    done = {"answer": "Agents plan.", "done": True}
    assert first == [metadata, {"chunk": "Agents "}, {"chunk": "plan."}, done]
    assert second == [metadata, {"chunk": "Agents plan."}, done]
    assert groq.calls == 1


def test_ask_and_stream_share_the_cache(api, groq):
    post_stream(api)

    assert post_ask(api) == RESPONSE.model_dump()
    assert groq.calls == 1


@pytest.mark.parametrize("post", [post_ask, post_stream])
def test_nothing_found_is_not_cached(api, opensearch, fake_redis, post):
    opensearch.search_unified.return_value = {"total": 0, "hits": []}

    post(api)
    post(api)

    assert fake_redis.data == {}
    assert opensearch.search_unified.call_count == 2  # searched again: the paper may be indexed by now


def test_failed_answers_are_not_cached(api, groq, fake_redis):
    groq.fail = True

    assert api.post("/api/v1/ask", json=QUESTION).status_code == 503
    events = post_stream(api)

    assert {"chunk": "Agents "} in events  # broke off halfway
    assert "error" in events[-1]
    assert fake_redis.data == {}


def test_questions_are_answered_when_redis_goes_down(api, fake_redis):
    fake_redis.down = True

    assert post_ask(api) == RESPONSE.model_dump()
    assert post_stream(api)[-1] == {"answer": "Agents plan.", "done": True}


def test_questions_are_answered_without_a_cache(api, groq):
    api.app.state.cache_client = None

    assert post_ask(api) == post_ask(api) == RESPONSE.model_dump()
    assert post_stream(api)[-1] == {"answer": "Agents plan.", "done": True}
    assert groq.calls == 3
