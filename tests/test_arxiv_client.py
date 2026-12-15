"""Tests for ArxivClient. No network access: HTTP requests are answered by a fake transport."""

import asyncio
import time
from functools import partial
from pathlib import Path

import httpx
import pytest

from src.config import ArxivSettings
from src.exceptions import ArxivAPIException, ArxivParseError, PDFDownloadException
from src.services.arxiv.client import ArxivClient

SAMPLE_XML = (Path(__file__).parent / "fixtures" / "arxiv_sample.xml").read_text()


@pytest.fixture
def client(tmp_path):
    settings = ArxivSettings(pdf_cache_dir=str(tmp_path), rate_limit_delay=0, search_category="cs.AI")
    return ArxivClient(settings)


@pytest.fixture
def fake_http(monkeypatch):
    """Answer every request with the given response; returns the list of requests made."""

    def install(status_code=200, content=SAMPLE_XML):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(status_code, content=content)

        fake_client = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
        monkeypatch.setattr("src.services.arxiv.client.httpx.AsyncClient", fake_client)
        return requests

    return install


def test_parse_response_extracts_fields(client):
    paper = client._parse_response(SAMPLE_XML)[0]

    assert paper.arxiv_id == "2401.00001v2"
    assert paper.title == "A Sample Paper About Agents"
    assert paper.authors == ["Ada Example", "Bob Sample"]
    assert paper.abstract == "We study agents. This is a sample abstract."
    assert paper.categories == ["cs.AI", "cs.LG"]
    assert paper.published_date == "2024-01-01T10:00:00Z"
    assert paper.pdf_url == "https://arxiv.org/pdf/2401.00001v2"  # http upgraded to https


def test_parse_response_returns_all_papers_and_skips_entries_without_id(client):
    papers = client._parse_response(SAMPLE_XML)

    assert [p.arxiv_id for p in papers] == ["2401.00001v2", "2401.00002v1"]


def test_parse_response_rejects_invalid_xml(client):
    with pytest.raises(ArxivParseError):
        client._parse_response("this is not xml")


def test_fetch_papers_sends_category_and_date_range(client, fake_http):
    requests = fake_http()

    papers = asyncio.run(client.fetch_papers(max_results=2, from_date="20240101", to_date="20240102"))

    assert len(papers) == 2
    url = str(requests[0].url)
    assert "cat:cs.AI" in url
    assert "submittedDate:[202401010000+TO+202401022359]" in url
    assert "max_results=2" in url


def test_fetch_papers_raises_on_http_error(client, fake_http):
    fake_http(status_code=503, content="")

    with pytest.raises(ArxivAPIException, match="503"):
        asyncio.run(client.fetch_papers())


@pytest.mark.parametrize(
    ("arxiv_id", "expected"),
    [("2401.00001v2", "2401.00001"), ("2401.00001", "2401.00001"), ("solv-int/9901001v1", "solv-int/9901001")],
)
def test_fetch_paper_by_id_removes_only_the_version(client, fake_http, arxiv_id, expected):
    requests = fake_http()

    asyncio.run(client.fetch_paper_by_id(arxiv_id))

    assert requests[0].url.params["id_list"] == expected


def test_download_pdf_saves_file_then_uses_cache(client, fake_http):
    requests = fake_http(content=b"%PDF-fake")
    paper = client._parse_response(SAMPLE_XML)[0]

    first = asyncio.run(client.download_pdf(paper))
    second = asyncio.run(client.download_pdf(paper))

    assert first == second
    assert first.read_bytes() == b"%PDF-fake"
    assert len(requests) == 1  # the second call did not download again


def test_interrupted_download_is_not_cached(tmp_path, monkeypatch):
    settings = ArxivSettings(
        pdf_cache_dir=str(tmp_path), rate_limit_delay=0, download_max_retries=2, download_retry_delay_base=0
    )
    client = ArxivClient(settings)
    paper = client._parse_response(SAMPLE_XML)[0]

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"%PDF-only the first part"
            raise httpx.ReadError("connection lost")

    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=BrokenStream()))
    monkeypatch.setattr("src.services.arxiv.client.httpx.AsyncClient", partial(httpx.AsyncClient, transport=transport))

    with pytest.raises(PDFDownloadException):
        asyncio.run(client.download_pdf(paper))

    assert list(tmp_path.iterdir()) == []  # nothing left that a later run could mistake for a complete PDF


def test_requests_made_together_are_spaced_out(tmp_path, monkeypatch):
    delay = 0.1
    client = ArxivClient(ArxivSettings(pdf_cache_dir=str(tmp_path), rate_limit_delay=delay))
    papers = client._parse_response(SAMPLE_XML)
    times = []

    def handler(request):
        times.append(time.monotonic())
        return httpx.Response(200, content=SAMPLE_XML)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr("src.services.arxiv.client.httpx.AsyncClient", partial(httpx.AsyncClient, transport=transport))

    async def run():
        await asyncio.gather(
            client.fetch_papers(),
            client.fetch_paper_by_id("2401.00001"),
            *(client.download_pdf(paper) for paper in papers),
        )

    asyncio.run(run())

    gaps = [later - earlier for earlier, later in zip(times, times[1:])]
    assert len(times) == 4
    assert min(gaps) >= delay * 0.7  # some slack for timer precision and request setup
