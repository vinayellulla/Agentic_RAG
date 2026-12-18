import asyncio
import json
from typing import Any, Dict, List

import httpx
import pytest

from src import gradio_app
from src.gradio_app import format_answer, parse_categories, stream_response

METADATA = {
    "sources": ["https://arxiv.org/pdf/1706.03762", "https://arxiv.org/pdf/1810.04805"],
    "chunks_used": 2,
    "search_mode": "hybrid",
}


def _sse(*events: Dict[str, Any]) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


@pytest.fixture
def fake_api(monkeypatch):
    """Answer every request with the given response. Records the JSON bodies that were sent."""
    sent: List[Dict[str, Any]] = []

    def install(response: httpx.Response) -> List[Dict[str, Any]]:
        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content))
            return response

        real_client = httpx.AsyncClient
        monkeypatch.setattr(
            gradio_app.httpx,
            "AsyncClient",
            lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
        )
        return sent

    return install


def _collect(**kwargs) -> List[str]:
    async def run() -> List[str]:
        return [text async for text in stream_response(**kwargs)]

    return asyncio.run(run())


def test_parse_categories():
    assert parse_categories(" cs.AI, ,cs.LG ") == ["cs.AI", "cs.LG"]
    assert parse_categories("") is None
    assert parse_categories(None) is None


def test_format_answer_without_metadata_is_only_the_answer():
    assert format_answer("Hello", {}) == "Hello"


def test_format_answer_lists_search_info_and_sources():
    text = format_answer("Transformers use attention.", METADATA)
    assert text.startswith("Transformers use attention.")
    assert "**Search mode:** hybrid" in text
    assert "**Chunks used:** 2" in text
    assert "1. [1706.03762](https://arxiv.org/pdf/1706.03762)" in text
    assert "more" not in text


def test_format_answer_shows_only_the_first_sources():
    sources = [f"https://arxiv.org/pdf/2401.0000{i}" for i in range(5)]
    text = format_answer("A", {**METADATA, "sources": sources})
    assert "3. [2401.00002]" in text
    assert "2401.00003" not in text
    assert "... and 2 more" in text


def test_empty_question_does_not_call_the_api(fake_api):
    sent = fake_api(httpx.Response(200))
    assert _collect(query="   ") == ["Please enter a question."]
    assert sent == []


def test_streams_the_answer_piece_by_piece(fake_api):
    body = _sse(METADATA, {"chunk": "Trans"}, {"chunk": "formers"}, {"answer": "Transformers", "done": True})
    sent = fake_api(httpx.Response(200, text=body))

    outputs = _collect(query=" What are transformers? ", top_k=4.0, categories="cs.AI, cs.LG")

    assert [out.split("\n")[0] for out in outputs] == ["Trans", "Transformers", "Transformers"]
    assert "**Search mode:** hybrid" in outputs[-1]
    assert sent == [
        {
            "query": "What are transformers?",
            "top_k": 4,
            "use_hybrid": True,
            "model": gradio_app.DEFAULT_MODEL,
            "categories": ["cs.AI", "cs.LG"],
        }
    ]


def test_shows_an_error_event(fake_api):
    fake_api(httpx.Response(200, text=_sse(METADATA, {"error": "Rate limit reached"})))
    assert _collect(query="Q") == ["**Error:** Rate limit reached"]


def test_shows_the_detail_of_an_error_status(fake_api):
    fake_api(httpx.Response(503, json={"detail": "GROQ_API_KEY is not set"}))
    assert _collect(query="Q") == ["**Error:** GROQ_API_KEY is not set (status 503)"]


def test_shows_validation_errors(fake_api):
    detail = [{"msg": "Input should be less than or equal to 5"}]
    fake_api(httpx.Response(422, json={"detail": detail}))
    assert _collect(query="Q") == ["**Error:** Input should be less than or equal to 5 (status 422)"]


def test_warns_when_the_stream_ends_early(fake_api):
    fake_api(httpx.Response(200, text=_sse(METADATA, {"chunk": "Half an answer"})))
    assert _collect(query="Q")[-1].endswith("*The answer may be incomplete.*")


def test_explains_when_the_api_is_not_running(monkeypatch):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        gradio_app.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(refuse), **kwargs),
    )
    [output] = _collect(query="Q")
    assert output.startswith("**Connection error:**")
    assert gradio_app.API_BASE_URL in output
