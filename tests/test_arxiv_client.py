from pathlib import Path

from src.services.arxiv.client import parse_feed

FIXTURE = Path(__file__).parent / "fixtures" / "arxiv_sample.xml"


def test_parse_feed_extracts_fields():
    papers = parse_feed(FIXTURE.read_text())

    assert len(papers) == 2
    first = papers[0]
    assert first.arxiv_id == "2401.00001"  # version suffix removed
    assert first.title == "A Sample Paper About Agents"
    assert first.authors == ["Ada Example", "Bob Sample"]
    assert first.categories == ["cs.AI", "cs.LG"]
    assert first.abstract == "We study agents. This is a sample abstract."  # whitespace normalized
    assert first.pdf_url == "http://arxiv.org/pdf/2401.00001v2"
    assert first.published_date == "2024-01-01T10:00:00Z"

def test_parse_feed_handles_old_style_ids_and_wrapped_titles():
    second = parse_feed(FIXTURE.read_text())[1]

    assert second.arxiv_id == "cs/0501001"
    assert second.title == "A Title That Wraps Across Lines"