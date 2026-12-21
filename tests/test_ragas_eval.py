"""Tests for the RAGAS eval: are scores and failures recorded correctly? No network needed: the agent and the judge are faked.

Needs the evals group: uv run --group evals pytest
"""

import asyncio
import json
from types import SimpleNamespace

import groq
import httpx
import pytest

pytest.importorskip("ragas", reason="RAGAS is in the evals group: uv run --group evals pytest")

import openai  # noqa: E402  comes with RAGAS
from evals.judges import JinaJudgeEmbeddings  # noqa: E402
from evals.ragas_eval import MAX_WAITS, METRICS, eval_answers, find_rate_limit, retry_after, summarize  # noqa: E402
from evals.run import EVALS_DIR  # noqa: E402
from src.exceptions import GroqException  # noqa: E402

QUESTION = {"question": "What is it?", "style": "exact", "arxiv_id": "2", "evidence": ["42"], "reference": "It is 42."}
CHUNKS = [{"arxiv_id": "2", "chunk_text": "The answer is 42."}]


def groq_limit(seconds):
    request = httpx.Request("POST", "https://groq.invalid")
    response = httpx.Response(429, headers={"retry-after": str(seconds)}, request=request)
    return groq.RateLimitError("slow down", response=response, body=None)


def openai_limit(seconds=None, message="Rate limit reached on tokens per minute (TPM)"):
    request = httpx.Request("POST", "https://groq.invalid")
    headers = {"retry-after": str(seconds)} if seconds is not None else {}
    response = httpx.Response(429, headers=headers, request=request)
    return openai.RateLimitError(message, response=response, body=None)


class FakeAgent:
    """Answers with the given chunks. An exception in the replies is raised instead, one per question."""

    def __init__(self, chunks=CHUNKS, *errors):
        self.chunks = chunks
        self.errors = list(errors)
        self.questions = []

    async def run(self, request):
        self.questions.append(request.query)
        if self.errors:
            raise self.errors.pop(0)
        return {"answer": "It is 42.", "chunks": self.chunks, "reasoning_steps": ["searched"]}


class FakeMetric:
    """Gives the replies one after the other. An exception is raised instead. The last one is repeated."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def ascore(self, **inputs):
        self.calls.append(inputs)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(value=reply)


def all_metrics(score=1.0):
    return {name: FakeMetric(score) for name in METRICS}


def evaluate(agent, metrics, questions=(QUESTION,)):
    return asyncio.run(eval_answers(list(questions), agent, metrics))


@pytest.fixture
def waits(monkeypatch):
    waited = []

    async def sleep(seconds):
        waited.append(seconds)

    monkeypatch.setattr("evals.ragas_eval.asyncio.sleep", sleep)
    return waited


def test_scores_every_metric_and_averages_them():
    metrics = all_metrics(0.8)
    second = {**QUESTION, "question": "And this?"}
    metrics["faithfulness"] = FakeMetric(1.0, 0.5)
    result = evaluate(FakeAgent(), metrics, [QUESTION, second])

    assert result["stopped"] is None
    assert result["summary"]["faithfulness"] == {"average": "0.75", "scored": "2/2"}
    assert result["summary"]["context_recall"] == {"average": "0.80", "scored": "2/2"}
    assert result["details"][0]["answer"] == "It is 42."
    assert result["details"][0]["arxiv_ids"] == ["2"]


def test_metrics_get_the_right_inputs():
    metrics = all_metrics()
    evaluate(FakeAgent(), metrics)
    contexts = ["The answer is 42."]
    assert metrics["faithfulness"].calls == [
        {"user_input": "What is it?", "response": "It is 42.", "retrieved_contexts": contexts}
    ]
    assert metrics["answer_relevancy"].calls == [{"user_input": "What is it?", "response": "It is 42."}]
    for name in ["context_precision", "context_recall"]:
        assert metrics[name].calls == [
            {"user_input": "What is it?", "reference": "It is 42.", "retrieved_contexts": contexts}
        ]


def test_an_answer_without_chunks_is_not_scored():
    metrics = all_metrics()
    detail = evaluate(FakeAgent(chunks=[]), metrics)["details"][0]
    assert detail["error"] == "The agent used no chunks"
    assert all(score is None for score in detail["scores"].values())
    assert metrics["faithfulness"].calls == []


def test_a_failing_metric_does_not_stop_the_others():
    metrics = all_metrics()
    metrics["context_precision"] = FakeMetric(ValueError("wrong format"))
    result = evaluate(FakeAgent(), metrics)
    detail = result["details"][0]
    assert detail["scores"]["context_precision"] is None
    assert "wrong format" in detail["errors"]["context_precision"]
    assert detail["scores"]["faithfulness"] == 1.0
    assert result["summary"]["context_precision"] == {"average": "-", "scored": "0/1"}


def test_a_failing_agent_is_recorded_and_the_next_question_goes_on():
    second = {**QUESTION, "question": "And this?"}
    result = evaluate(FakeAgent(CHUNKS, GroqException("broken")), all_metrics(), [QUESTION, second])
    assert "broken" in result["details"][0]["error"]
    assert result["details"][1]["scores"]["faithfulness"] == 1.0


def test_waits_for_the_limit_per_minute(waits):
    metrics = all_metrics()
    metrics["faithfulness"] = FakeMetric(openai_limit(7), 0.9)
    result = evaluate(FakeAgent(), metrics)
    assert waits == [8]
    assert result["details"][0]["scores"]["faithfulness"] == 0.9


def test_daily_limit_stops_and_keeps_the_results_so_far(waits):
    second = {**QUESTION, "question": "And this?"}
    metrics = all_metrics()
    metrics["faithfulness"] = FakeMetric(1.0, openai_limit(3600))
    result = evaluate(FakeAgent(), metrics, [QUESTION, second])
    assert "1 of 2" in result["stopped"]
    assert len(result["details"]) == 1
    assert waits == []


def test_daily_limit_in_the_agent_stops_too():
    wrapped = GroqException("limit")
    wrapped.__cause__ = groq_limit(3600)
    result = evaluate(FakeAgent(CHUNKS, wrapped), all_metrics())
    assert "0 of 1" in result["stopped"]


def test_rate_limit_is_found_inside_other_errors():
    limit = openai_limit(12)
    try:
        try:
            raise limit
        except openai.RateLimitError as e:
            raise RuntimeError("the judge failed") from e
    except RuntimeError as e:
        assert find_rate_limit(e) is limit
    assert find_rate_limit(ValueError("other")) is None


def test_wait_comes_from_the_header_or_the_message():
    assert retry_after(openai_limit(12)) == 12
    assert retry_after(openai_limit(message="TPM. Please try again in 6.5s.")) == 6.5
    assert retry_after(openai_limit(message="TPM. Please try again in 1m2.5s.")) == 62.5
    assert retry_after(openai_limit()) == 30


def test_daily_limit_is_recognized_from_the_message(waits):
    metrics = all_metrics()
    metrics["faithfulness"] = FakeMetric(openai_limit(5, message="Limit reached on requests per day (RPD)"))
    result = evaluate(FakeAgent(), metrics)
    assert "requests per day" in result["stopped"]
    assert waits == []


def test_a_request_too_large_stops_without_waiting(waits):
    metrics = all_metrics()
    metrics["faithfulness"] = FakeMetric(openai_limit(5, message="Request too large: Limit 1000, Requested 2048"))
    result = evaluate(FakeAgent(), metrics)
    assert "Request too large" in result["stopped"]
    assert waits == []


def test_gives_up_when_waiting_does_not_help(waits):
    metrics = all_metrics()
    metrics["faithfulness"] = FakeMetric(openai_limit(5))
    result = evaluate(FakeAgent(), metrics)
    assert len(waits) == MAX_WAITS
    assert "tokens per minute" in result["stopped"]


def test_summary_of_nothing():
    assert summarize([]) == {name: {"average": "-", "scored": "0/0"} for name in METRICS}


def test_jina_adapter_embeds_as_search_queries():
    class FakeJina:
        async def embed_query(self, text):
            return [float(len(text))]

    embeddings = JinaJudgeEmbeddings(FakeJina())
    assert asyncio.run(embeddings.aembed_texts(["ab", "abc"])) == [[2.0], [3.0]]


def test_reference_answers_are_complete():
    questions = json.loads((EVALS_DIR / "questions.json").read_text())["search"]
    with_reference = [item for item in questions if "reference" in item]
    assert with_reference, "no question has a reference answer"
    assert all(item["reference"].strip() for item in with_reference)
