"""Turn papers into chunks with embeddings and store them in OpenSearch."""

import logging
from datetime import timezone
from typing import Any, Dict, Iterable, List

import httpx
from opensearchpy.exceptions import OpenSearchException

from src.models.paper import Paper
from src.services.embeddings.jina_client import EMBEDDING_MODEL, EmbeddingsError, JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient

from .text_chunker import TextChunk, TextChunker

logger = logging.getLogger(__name__)


class HybridIndexer:
    def __init__(self, chunker: TextChunker, embeddings: JinaEmbeddingsClient, opensearch: OpenSearchClient):
        self.chunker = chunker
        self.embeddings = embeddings
        self.opensearch = opensearch

    async def index_papers(self, papers: Iterable[Paper]) -> Dict[str, Any]:
        """Index every paper that is new or has changed. One failed paper does not stop the others.

        :returns: Counts of papers and chunks, and one error message per failed paper
        """
        results: Dict[str, Any] = {"papers_indexed": 0, "papers_unchanged": 0, "chunks_indexed": 0, "errors": []}

        for paper in papers:
            try:
                # Embeddings cost API tokens, so do not create them again for the same text
                if self.opensearch.get_chunks_version(paper.arxiv_id) == self._version(paper):
                    results["papers_unchanged"] += 1
                    continue
                results["chunks_indexed"] += await self.index_paper(paper)
                results["papers_indexed"] += 1
            except (httpx.HTTPError, EmbeddingsError, OpenSearchException) as e:
                logger.exception(f"Chunks not indexed for paper {paper.arxiv_id}")
                results["errors"].append(f"{paper.arxiv_id}: {e}")

        return results

    async def index_paper(self, paper: Paper) -> int:
        """Chunk, embed and store one paper, replacing its old chunks.

        :returns: Number of chunks stored
        """
        chunks = self.chunker.chunk_paper(abstract=paper.abstract, full_text=paper.raw_text, sections=paper.sections)

        # Embed before touching OpenSearch: if this fails, the old chunks stay searchable
        embeddings = await self.embeddings.embed_passages([self._text_to_embed(paper, chunk) for chunk in chunks])
        documents = [self._to_document(paper, chunk, vector) for chunk, vector in zip(chunks, embeddings, strict=True)]

        self.opensearch.replace_paper_chunks(paper.arxiv_id, documents)
        logger.info(f"Indexed {len(documents)} chunks for paper {paper.arxiv_id}")
        return len(documents)

    @staticmethod
    def _version(paper: Paper) -> str:
        return paper.updated_at.astimezone(timezone.utc).isoformat()

    @staticmethod
    def _text_to_embed(paper: Paper, chunk: TextChunk) -> str:
        """A chunk alone can be ambiguous ("our method improves this"), so add which paper and section it is from."""
        return "\n".join(part for part in [paper.title, chunk.section_title, chunk.text] if part)

    def _to_document(self, paper: Paper, chunk: TextChunk, embedding: List[float]) -> Dict[str, Any]:
        """Build the fields listed in ARXIV_PAPERS_CHUNKS_MAPPING."""
        return {
            "chunk_id": f"{paper.arxiv_id}_{chunk.chunk_index}",
            "arxiv_id": paper.arxiv_id,
            "paper_id": str(paper.id),
            "chunk_index": chunk.chunk_index,
            "chunk_text": chunk.text,
            "chunk_word_count": chunk.word_count,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "section_title": chunk.section_title,
            "embedding": embedding,
            "embedding_model": EMBEDDING_MODEL,
            # Copied from the paper so that a search needs no second lookup
            "title": paper.title,
            "authors": ", ".join(paper.authors),
            "abstract": paper.abstract,
            "categories": paper.categories,
            "pdf_url": paper.pdf_url,
            "published_date": paper.published_date,
            "created_at": paper.created_at,
            "updated_at": self._version(paper),
        }
