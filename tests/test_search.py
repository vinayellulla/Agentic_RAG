"""Tests for paper search. No OpenSearch needed: a fake connection records queries and returns canned results."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import RequestError

from src.models.paper import Paper
from src.routers import search
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.query_builder import QueryBuilder

URL = "/api/v1/search"

SAMPLE_RESPONSE = {
    "hits": {
        "total": {"value": 12},
        "hits": [
            {
                "_score": 3.5,
                "_source": {
                    "arxiv_id": "2401.00001v2",
                    "title": "A Sample Paper About Agents",
                    "authors": "Ada Example, Bob Sample",
                    "abstract": "We study agents.",
                    "categories": ["cs.AI"],
                    "published_date": "2024-01-01T10:00:00Z",
                    "pdf_url": "https://arxiv.org/pdf/2401.00001v2",
                },
                "highlight": {"title": ["A Sample Paper About <mark>Agents</mark>"]},
            }
        ],
    }
}


@pytest.fixture
def opensearch():
    """The real OpenSearchClient with its connection replaced by a fake."""
    settings = SimpleNamespace(opensearch=SimpleNamespace(index_name="arxiv-papers", chunk_index_suffix="chunks"))
    client = OpenSearchClient("http://opensearch.invalid:9200", settings)
    client.client = MagicMock()
    client.client.search.return_value = SAMPLE_RESPONSE
    return client


@pytest.fixture
def api(opensearch):
    """An app with only the search router, so no database or PDF parser is started."""
    app = FastAPI()
    app.state.opensearch_client = opensearch
    app.include_router(search.router, prefix="/api/v1")
    return TestClient(app)


def sent_query(opensearch):
    """The query body that was sent to OpenSearch."""
    return opensearch.client.search.call_args.kwargs["body"]


# Query builder


def test_query_searches_paper_fields_with_typo_tolerance():
    match = QueryBuilder("agents").build()["query"]["bool"]["must"][0]["multi_match"]

    assert match["query"] == "agents"
    assert match["fields"] == ["title^3", "abstract^2", "authors^1", "raw_text^1"]
    assert match["fuzziness"] == "AUTO"


def test_query_defaults_to_relevance_without_filters():
    body = QueryBuilder("agents").build()

    assert "sort" not in body
    assert "filter" not in body["query"]["bool"]


def test_query_filters_by_category():
    body = QueryBuilder("agents", categories=["cs.AI", "cs.LG"]).build()

    assert body["query"]["bool"]["filter"] == [{"terms": {"categories": ["cs.AI", "cs.LG"]}}]


def test_query_sorts_newest_first():
    body = QueryBuilder("agents", latest_papers=True).build()

    # "_score" must stay in the sort: without it OpenSearch returns null scores, which SearchHit rejects
    assert body["sort"] == [{"published_date": {"order": "desc"}}, "_score"]


def test_blank_query_matches_everything_newest_first():
    body = QueryBuilder("  ").build()

    assert body["query"]["bool"]["must"] == [{"match_all": {}}]
    assert body["sort"][0] == {"published_date": {"order": "desc"}}


# Search endpoints


def test_get_search_returns_results(api, opensearch):
    response = api.get(URL, params={"query": "agents"})

    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "agents"
    assert data["total"] == 12
    assert data["size"] == 10
    assert data["from"] == 0
    assert data["search_mode"] == "bm25"

    hit = data["hits"][0]
    assert hit["arxiv_id"] == "2401.00001v2"
    assert hit["score"] == 3.5
    assert hit["highlights"] == {"title": ["A Sample Paper About <mark>Agents</mark>"]}
    assert opensearch.client.search.call_args.kwargs["index"] == "arxiv-papers"


@pytest.mark.parametrize("method", ["get", "post"])
def test_search_options_reach_opensearch(api, opensearch, method):
    options = {"query": "agents", "size": 5, "from": 10, "categories": ["cs.AI", "cs.LG"], "latest_papers": True}
    response = api.get(URL, params=options) if method == "get" else api.post(URL, json=options)

    assert response.status_code == 200
    assert (response.json()["size"], response.json()["from"]) == (5, 10)
    assert sent_query(opensearch) == QueryBuilder(
        "agents", size=5, from_=10, categories=["cs.AI", "cs.LG"], latest_papers=True
    ).build()


def test_search_without_matches(api, opensearch):
    opensearch.client.search.return_value = {"hits": {"total": {"value": 0}, "hits": []}}

    response = api.get(URL, params={"query": "nothing"})

    assert response.status_code == 200
    assert response.json()["total"] == 0
    assert response.json()["hits"] == []


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"query": ""},
        {"query": "a" * 501},
        {"query": "agents", "size": 0},
        {"query": "agents", "size": 51},
        {"query": "agents", "from": -1},
        {"query": "agents", "from": 9951},
    ],
)
def test_invalid_search_is_rejected(api, opensearch, options):
    assert api.get(URL, params=options).status_code == 422
    assert api.post(URL, json=options).status_code == 422
    opensearch.client.search.assert_not_called()


@pytest.mark.parametrize("method", ["get", "post"])
def test_search_returns_503_when_opensearch_is_down(api, opensearch, method):
    opensearch.client.search.side_effect = OpenSearchConnectionError("N/A", "connection refused", None)

    response = api.get(URL, params={"query": "agents"}) if method == "get" else api.post(URL, json={"query": "agents"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Search is currently unavailable"}


# Papers index


def test_create_papers_index_only_when_missing(opensearch):
    opensearch.client.indices.exists.return_value = False
    assert opensearch.create_papers_index() is True

    opensearch.client.indices.exists.return_value = True
    assert opensearch.create_papers_index() is False
    opensearch.client.indices.create.assert_called_once()


def test_create_papers_index_ignores_simultaneous_creation(opensearch):
    opensearch.client.indices.exists.return_value = False
    opensearch.client.indices.create.side_effect = RequestError(400, "resource_already_exists_exception", {})

    assert opensearch.create_papers_index() is False


def test_index_papers_reports_rejected_papers(opensearch, monkeypatch):
    sent = []

    def fake_bulk(client, actions, **kwargs):
        sent.extend(actions)
        return 1, [{"index": {"_id": "2401.00002v1", "error": "bad date"}}]

    monkeypatch.setattr("src.services.opensearch.client.helpers.bulk", fake_bulk)
    papers = [
        Paper(
            arxiv_id=arxiv_id,
            title="A Sample Paper",
            authors=["Ada Example", "Bob Sample"],
            abstract="We study agents.",
            categories=["cs.AI"],
            published_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        )
        for arxiv_id in ["2401.00001v2", "2401.00002v1"]
    ]

    result = opensearch.index_papers(papers)

    assert result == {"indexed": 1, "errors": ["2401.00002v1: bad date"]}
    assert [action["_id"] for action in sent] == ["2401.00001v2", "2401.00002v1"]
    assert sent[0]["_index"] == "arxiv-papers"
    assert sent[0]["_source"]["authors"] == "Ada Example, Bob Sample"
