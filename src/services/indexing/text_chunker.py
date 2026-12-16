"""Split a paper into chunks small enough to search and to pass to an LLM."""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

# A reference list matches almost any query on the topic but never answers it
SKIPPED_SECTIONS = {"references", "bibliography"}


@dataclass
class TextChunk:
    """One searchable piece of a paper."""

    text: str
    section_title: Optional[str]
    chunk_index: int  # position of the chunk in the paper, starting at 0
    word_count: int
    start_char: int  # position of the chunk inside its section text
    end_char: int


@dataclass
class _Section:
    title: Optional[str]
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


class TextChunker:
    """Chunk by section where possible.

    - The abstract comes first.
    - Sections under min_chunk_size words are joined with the next section.
    - Sections over chunk_size words are split into parts that share overlap_size words.
    """

    def __init__(self, chunk_size: int = 600, overlap_size: int = 100, min_chunk_size: int = 100, section_based: bool = True):
        if not 0 <= overlap_size < chunk_size:
            raise ValueError("overlap_size must be at least 0 and smaller than chunk_size")

        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.min_chunk_size = min_chunk_size
        self.section_based = section_based

    def chunk_paper(
        self, abstract: str, full_text: Optional[str] = None, sections: Optional[List[Dict[str, str]]] = None
    ) -> List[TextChunk]:
        """Split one paper into chunks.

        :param abstract: Abstract from arXiv
        :param full_text: Text of the whole PDF, used when there are no sections
        :param sections: Sections as stored in PostgreSQL: [{"title": ..., "content": ...}]
        :returns: Chunks in reading order
        """
        parts = [_Section("Abstract", abstract.strip())] if abstract.strip() else []

        body = self._clean_sections(sections or [], abstract) if self.section_based else []
        if body:
            parts = self._join_small_sections(parts + body)
        elif full_text and full_text.strip():
            parts.append(_Section(None, full_text.strip()))

        chunks: List[TextChunk] = []
        for part in parts:
            for start, end in self._split(part.text):
                text = part.text[start:end]
                chunks.append(
                    TextChunk(
                        text=text,
                        section_title=part.title,
                        chunk_index=len(chunks),
                        word_count=len(text.split()),
                        start_char=start,
                        end_char=end,
                    )
                )
        return chunks

    @staticmethod
    def _clean_sections(sections: List[Dict[str, str]], abstract: str) -> List[_Section]:
        """Drop empty sections, reference lists and the PDF's own copy of the abstract."""
        cleaned = []
        for section in sections:
            title, content = section["title"].strip(), section["content"].strip()
            name = re.sub(r"^[\d.\s]+", "", title).lower()  # "7. References" -> "references"

            if not content or name in SKIPPED_SECTIONS or (name == "abstract" and abstract.strip()):
                continue
            # The heading stays in the text so that it can be searched and the LLM sees it
            cleaned.append(_Section(title, f"{title}\n{content}"))
        return cleaned

    def _join_small_sections(self, sections: List[_Section]) -> List[_Section]:
        joined: List[_Section] = []
        waiting: List[_Section] = []  # small sections that still need more text

        for section in sections:
            waiting.append(section)
            if sum(part.word_count for part in waiting) >= self.min_chunk_size:
                joined.append(self._join(waiting))
                waiting = []

        if waiting:  # the paper ended on a small section: attach it to the one before
            previous = [joined.pop()] if joined else []
            joined.append(self._join(previous + waiting))
        return joined

    @staticmethod
    def _join(sections: List[_Section]) -> _Section:
        return _Section(
            title=" + ".join(section.title for section in sections),
            text="\n\n".join(section.text for section in sections),
        )

    def _split(self, text: str) -> List[tuple[int, int]]:
        """Find the start and end character of each chunk in the text."""
        words = [match.span() for match in re.finditer(r"\S+", text)]
        spans = []
        first = 0
        while True:
            last = first + self.chunk_size
            # Include a short remainder here instead of creating a tiny final chunk
            if len(words) - last < self.min_chunk_size:
                last = len(words)
            spans.append((words[first][0], words[last - 1][1]))
            if last == len(words):
                return spans
            first = last - self.overlap_size
