"""Tests for embeddings, chunk indexing and hybrid search. No network needed: Jina and OpenSearch are faked."""

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import RequestError
from opensearchpy.helpers import BulkIndexError

from src.models.paper import Paper
from src.routers import hybrid_search
from src.services.embeddings.jina_client import BATCH_SIZE, EmbeddingsError, JinaEmbeddingsClient
from src.services.indexing.hybrid_indexer import HybridIndexer
from src.services.indexing.text_chunker import TextChunker
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.index_config_hybrid import ARXIV_PAPERS_CHUNKS_MAPPING

URL = "/api/v1/hybrid-search/"
CHUNK = {
    "_id": "2401.00001v2_3",
    "_score": 0.03,
    "_source": {
        "arxiv_id": "2401.00001v2",
        "title": "A Sample Paper",
        "authors": "Ada Example",
        "abstract": "We study agents.",
        "published_date": "2024-01-01T10:00:00Z",
        "pdf_url": "https://arxiv.org/pdf/2401.00001v2",
        "chunk_text": "Agents plan.",
        "section_title": "Method",
    },
}


class FakeJina:
    """Answers embedding requests. Set `statuses` to make the first requests fail."""

    def __init__(self):
        self.requests = []
        self.statuses = []
        self.client = JinaEmbeddingsClient("test-key", retry_delay=0)
        self.client.client = httpx.AsyncClient(base_url="https://jina.invalid/v1", transport=httpx.MockTransport(self.answer))

    def answer(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if self.statuses:
            return httpx.Response(self.statuses.pop(0))
        # Reversed, because the order of "data" must not matter
        data = [{"index": i, "embedding": [float(len(text))]} for i, text in enumerate(body["input"])]
        return httpx.Response(200, json={"data": data[::-1]})


@pytest.fixture
def jina():
    return FakeJina()


@pytest.fixture
def opensearch():
    settings = SimpleNamespace(opensearch=SimpleNamespace(index_name="arxiv-papers", chunk_index_suffix="chunks"))
    client = OpenSearchClient("http://opensearch.invalid:9200", settings)
    client.client = MagicMock()
    client.client.search.return_value = {"hits": {"total": {"value": 1}, "hits": [CHUNK]}}
    return client


@pytest.fixture
def api(opensearch, jina):
    app = FastAPI()
    app.state.opensearch_client = opensearch
    app.state.embeddings_service = jina.client
    app.include_router(hybrid_search.router, prefix="/api/v1")
    return TestClient(app)


def sent_query(opensearch):
    return opensearch.client.search.call_args.kwargs["body"]


def make_paper(arxiv_id="2401.00001v2"):
    now = datetime(2024, 1, 2, tzinfo=timezone.utc)
    return Paper(
        arxiv_id=arxiv_id,
        title="A Sample Paper",
        authors=["Ada Example", "Bob Sample"],
        abstract="We study agents.",
        sections=[{"title": "Method", "content": "agents plan " * 400}],
        categories=["cs.AI"],
        published_date=now,
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        created_at=now,
        updated_at=now,
    )


# Embeddings


def test_passages_are_sent_in_batches_and_keep_their_order(jina):
    texts = ["x" * length for length in range(1, BATCH_SIZE + 6)]

    embeddings = asyncio.run(jina.client.embed_passages(texts))

    assert embeddings == [[float(len(text))] for text in texts]
    assert [len(request["input"]) for request in jina.requests] == [BATCH_SIZE, 5]
    assert jina.requests[0]["task"] == "retrieval.passage"


def test_passages_are_retried_after_rate_limit(jina):
    jina.statuses = [429, 503]

    assert asyncio.run(jina.client.embed_passages(["abc"])) == [[3.0]]


def test_wrong_api_key_is_not_retried(jina):
    jina.statuses = [401]

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(jina.client.embed_passages(["abc"]))
    assert len(jina.requests) == 1


def test_unexpected_answer_is_reported(jina):
    jina.client.client = httpx.AsyncClient(
        base_url="https://jina.invalid", transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"data": []}))
    )
    with pytest.raises(EmbeddingsError):
        asyncio.run(jina.client.embed_query("abc"))


# Indexing


def test_index_paper_stores_chunks_that_fit_the_mapping(jina):
    opensearch = MagicMock()

    count = asyncio.run(HybridIndexer(TextChunker(), jina.client, opensearch).index_paper(make_paper()))

    arxiv_id, documents = opensearch.replace_paper_chunks.call_args.args
    assert count == len(documents) == 2
    assert [doc["chunk_id"] for doc in documents] == [f"{arxiv_id}_0", f"{arxiv_id}_1"]
    # The index is "strict": it rejects documents with a field that is not in the mapping
    assert set(documents[0]) <= set(ARXIV_PAPERS_CHUNKS_MAPPING["mappings"]["properties"])
    assert jina.requests[0]["input"][0].startswith("A Sample Paper\n")


def test_unchanged_paper_is_not_embedded_again(jina):
    paper = make_paper()
    opensearch = MagicMock()
    opensearch.get_chunks_version.return_value = paper.updated_at.isoformat()

    results = asyncio.run(HybridIndexer(TextChunker(), jina.client, opensearch).index_papers([paper]))

    assert results == {"papers_indexed": 0, "papers_unchanged": 1, "chunks_indexed": 0, "errors": []}
    assert jina.requests == []


def test_failed_embedding_keeps_old_chunks_and_other_papers(jina):
    jina.statuses = [400]
    opensearch = MagicMock()
    opensearch.get_chunks_version.return_value = None
    papers = [make_paper("2401.00001v1"), make_paper("2401.00002v1")]

    results = asyncio.run(HybridIndexer(TextChunker(), jina.client, opensearch).index_papers(papers))

    assert results["papers_indexed"] == 1
    assert len(results["errors"]) == 1
    assert [call.args[0] for call in opensearch.replace_paper_chunks.call_args_list] == ["2401.00002v1"]


def test_half_stored_paper_is_removed(opensearch, monkeypatch):
    monkeypatch.setattr(
        "src.services.opensearch.client.helpers.bulk", MagicMock(side_effect=BulkIndexError("1 document failed", []))
    )
    with pytest.raises(BulkIndexError):
        opensearch.replace_paper_chunks("2401.00001v2", [{"chunk_id": "2401.00001v2_0"}])

    assert opensearch.client.delete_by_query.call_count == 2  # once before storing, once to clean up


# Search endpoint


def test_hybrid_search(api, opensearch, jina):
    response = api.post(URL, json={"query": "agents", "size": 5, "from": 10, "categories": ["cs.AI"]})

    assert response.status_code == 200
    data = response.json()
    assert (data["search_mode"], data["total"], data["from"]) == ("hybrid", 1, 10)
    assert data["hits"][0]["section_name"] == "Method"
    assert data["hits"][0]["chunk_id"] == "2401.00001v2_3"
    assert jina.requests[0]["task"] == "retrieval.query"

    keyword, vector = sent_query(opensearch)["query"]["hybrid"]["queries"]
    category_filter = {"terms": {"categories": ["cs.AI"]}}
    assert keyword["bool"]["filter"] == [category_filter]
    assert vector["knn"]["embedding"]["filter"] == category_filter
    assert opensearch.client.search.call_args.kwargs["index"] == "arxiv-papers-chunks"


@pytest.mark.parametrize("options", [{"use_hybrid": False}, {"latest_papers": True}])
def test_keyword_search_creates_no_embedding(api, opensearch, jina, options):
    response = api.post(URL, json={"query": "agents", **options})

    assert response.json()["search_mode"] == "bm25"
    assert "hybrid" not in sent_query(opensearch)["query"]
    assert jina.requests == []


def test_falls_back_to_keywords_when_jina_fails(api, jina):
    jina.statuses = [500]

    response = api.post(URL, json={"query": "agents"})

    assert response.status_code == 200
    assert response.json()["search_mode"] == "bm25"


def test_falls_back_to_keywords_without_api_key(api):
    api.app.state.embeddings_service = None

    assert api.post(URL, json={"query": "agents"}).json()["search_mode"] == "bm25"


def test_returns_503_when_opensearch_is_down(api, opensearch):
    opensearch.client.search.side_effect = OpenSearchConnectionError("N/A", "connection refused", None)

    assert api.post(URL, json={"query": "agents"}).status_code == 503


def test_page_after_the_last_result_is_empty(api, opensearch):
    error = {"error": {"caused_by": {"reason": "Reached end of search result, increase pagination_depth value"}}}
    first_page = opensearch.client.search.return_value
    opensearch.client.search.side_effect = [RequestError(400, "search_phase_execution_exception", error), first_page]

    response = api.post(URL, json={"query": "agents", "from": 200})

    assert response.status_code == 200
    assert (response.json()["total"], response.json()["hits"]) == (1, [])


def test_other_search_errors_are_not_hidden(api, opensearch):
    opensearch.client.search.side_effect = RequestError(400, "parsing_exception", {})

    assert api.post(URL, json={"query": "agents"}).status_code == 503
