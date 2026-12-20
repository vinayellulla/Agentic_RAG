"""Tests for the evals: is right counted as right, and wrong as wrong? No network needed: search and the LLM are faked."""

import asyncio
import json
from types import SimpleNamespace

import groq
import httpx
import pytest

from evals.run import EVALS_DIR, check_questions, eval_decisions, eval_search
from evals.scoring import as_score, count_within, evidence_rank, paper_rank
from src.services.agents.models import GuardrailResult

HITS = [
    {"arxiv_id": "1", "title": "Other", "chunk_text": "The answer is 42."},
    {"arxiv_id": "2", "title": "Right", "chunk_text": "An introduction."},
    {"arxiv_id": "2", "title": "Right", "chunk_text": "The Answer is 42."},
]
SEARCH_QUESTION = {"question": "What is it?", "style": "exact", "arxiv_id": "2", "evidence": ["answer is 42"]}


class FakeSearch:
    def __init__(self, hits=HITS):
        self.hits = hits

    def search_unified(self, query, query_embedding=None, size=10):
        return {"hits": self.hits[:size] if query_embedding else []}  # keyword search finds nothing

    def search_chunks_vector(self, query_embedding, size=10):
        return {"hits": self.hits[:size]}

    def get_chunks_by_paper(self, arxiv_id):
        return [hit for hit in self.hits if hit["arxiv_id"] == arxiv_id]


class FakeEmbeddings:
    async def embed_query(self, query):
        return [0.1]


class FakeLLM:
    """Gives the replies one after the other. An exception is raised instead. The last one is repeated."""

    model_name = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)

    def with_structured_output(self, schema, **kwargs):
        async def ainvoke(messages):
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            if isinstance(reply, Exception):
                raise reply
            name = "in_scope" if schema is GuardrailResult else "relevant"
            return schema(**{name: reply, "reason": "because"})

        return SimpleNamespace(ainvoke=ainvoke)


def rate_limit(seconds):
    response = httpx.Response(
        429, headers={"retry-after": str(seconds)}, request=httpx.Request("POST", "https://groq.invalid")
    )
    return groq.RateLimitError("slow down", response=response, body=None)


def decide(llm):
    questions = {"search": [SEARCH_QUESTION], "in_scope": ["a"], "out_of_scope": ["b"], "not_in_papers": ["c"]}
    return asyncio.run(eval_decisions(questions, FakeSearch(), FakeEmbeddings(), llm))


def test_paper_rank_is_the_first_chunk_of_the_paper():
    assert paper_rank(HITS, "2") == 2
    assert paper_rank(HITS, "3") is None


def test_evidence_must_be_in_the_right_paper():
    assert evidence_rank(HITS, "2", ["answer is 42"]) == 3  # chunk 1 has the words, but is another paper
    assert evidence_rank(HITS, "2", ["missing", "introduction"]) == 2  # one phrase is enough
    assert evidence_rank(HITS, "2", ["missing"]) is None
    assert evidence_rank(HITS, "2", ["INTRODUCTION"]) == 2  # capitals do not matter


def test_count_within_includes_the_limit():
    assert count_within([1, 3, 4, None], 3) == 2


def test_score_shows_the_counts():
    assert as_score(27, 30) == "27/30 (90%)"
    assert as_score(0, 0) == "0/0"


def test_search_eval_compares_the_modes():
    summary = asyncio.run(eval_search([SEARCH_QUESTION], FakeSearch(), FakeEmbeddings()))["summary"]
    assert summary["all, bm25"]["right paper in top 3"] == "0/1 (0%)"
    assert summary["all, hybrid"] == {
        "right paper first": "0/1 (0%)",
        "right paper in top 3": "1/1 (100%)",
        "right passage in top 3": "1/1 (100%)",
    }


def test_answer_missing_from_the_index_stops_the_eval():
    check_questions([SEARCH_QUESTION], FakeSearch())
    with pytest.raises(SystemExit, match="not in the index"):
        check_questions([SEARCH_QUESTION], FakeSearch(hits=HITS[:2]))


def test_an_agent_that_accepts_everything_fails_the_bad_questions():
    summary = decide(FakeLLM(True))["summary"]
    assert [scores["right"] for scores in summary.values()] == ["1/1 (100%)", "0/1 (0%)"] * 2


def test_no_reply_is_not_counted_as_right():
    summary = decide(FakeLLM(ValueError("wrong format")))["summary"]
    assert all(scores == {"right": "0/1 (0%)", "no reply": "1"} for scores in summary.values())


def test_waits_for_the_limit_per_minute(monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr("evals.run.asyncio.sleep", sleep)
    result = decide(FakeLLM(rate_limit(7), True))
    assert waits == [8]
    assert result["stopped"] is None and len(result["details"]) == 4


def test_daily_limit_stops_and_keeps_the_results_so_far():
    result = decide(FakeLLM(True, rate_limit(3600)))
    assert "1 of 4" in result["stopped"]
    assert len(result["details"]) == 1


def test_questions_file_is_complete():
    questions = json.loads((EVALS_DIR / "questions.json").read_text())
    for item in questions["search"]:
        assert item["style"] in ("exact", "reworded") and item["arxiv_id"] and item["evidence"]
    every = [item["question"] for item in questions["search"]]
    every += questions["not_in_papers"] + questions["in_scope"] + questions["out_of_scope"]
    assert len(every) == len(set(every))
