import pytest

from src.services.indexing.text_chunker import TextChunker


def words(count, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(count))


def section(title, count):
    return {"title": title, "content": words(count)}


ABSTRACT = words(120, "abstract")


def test_each_normal_section_is_one_chunk():
    chunks = TextChunker().chunk_paper(ABSTRACT, sections=[section("Introduction", 300), section("Method", 400)])

    assert [chunk.section_title for chunk in chunks] == ["Abstract", "Introduction", "Method"]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]
    assert chunks[1].text.startswith("Introduction\nw0 w1")


def test_small_sections_are_joined_with_the_next_one():
    sections = [section("Method", 20), section("Model", 300), section("Limits", 30)]
    chunks = TextChunker().chunk_paper(ABSTRACT, sections=sections)

    # "Limits" has no next section, so it is attached to the previous chunk
    assert [chunk.section_title for chunk in chunks] == ["Abstract", "Method + Model + Limits"]


def test_long_section_is_split_with_overlap_and_loses_no_words():
    chunks = TextChunker(chunk_size=600, overlap_size=100).chunk_paper("", full_text=words(2000))

    assert len(chunks) == 4
    for previous, following in zip(chunks, chunks[1:]):
        assert previous.text.split()[-100:] == following.text.split()[:100]
    assert {word for chunk in chunks for word in chunk.text.split()} == set(words(2000).split())


def test_short_remainder_does_not_become_its_own_chunk():
    chunks = TextChunker(chunk_size=600, min_chunk_size=100).chunk_paper("", full_text=words(650))

    assert [chunk.word_count for chunk in chunks] == [650]


def test_sections_with_the_same_title_are_both_kept():
    chunks = TextChunker().chunk_paper("", sections=[section("Results", 200), section("Results", 300)])

    assert [chunk.word_count for chunk in chunks] == [201, 301]


def test_references_empty_sections_and_second_abstract_are_dropped():
    sections = [section("ABSTRACT", 150), section("1 Introduction", 200), section("Notes", 0), section("7. References", 900)]
    chunks = TextChunker().chunk_paper(ABSTRACT, sections=sections)

    assert [chunk.section_title for chunk in chunks] == ["Abstract", "1 Introduction"]


@pytest.mark.parametrize("sections, section_based", [(None, True), ([], True), ([section("Intro", 200)], False)])
def test_full_text_is_used_without_sections(sections, section_based):
    chunks = TextChunker(section_based=section_based).chunk_paper(ABSTRACT, full_text=words(300), sections=sections)

    assert [(chunk.section_title, chunk.word_count) for chunk in chunks] == [("Abstract", 120), (None, 300)]


def test_paper_without_pdf_text_still_gets_its_abstract():
    assert [chunk.text for chunk in TextChunker().chunk_paper("A short abstract.")] == ["A short abstract."]


def test_character_positions_match_the_text():
    text = words(1500).replace("w7 ", "w7\n\n")
    for chunk in TextChunker().chunk_paper("", full_text=text):
        assert text[chunk.start_char : chunk.end_char] == chunk.text


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, overlap_size=100)
