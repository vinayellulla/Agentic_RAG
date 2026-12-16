from src.config import Settings
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient

from .hybrid_indexer import HybridIndexer
from .text_chunker import TextChunker


def make_hybrid_indexer(settings: Settings, embeddings: JinaEmbeddingsClient, opensearch: OpenSearchClient) -> HybridIndexer:
    """Create the indexer with the chunk sizes from the settings."""
    chunker = TextChunker(
        chunk_size=settings.chunking.chunk_size,
        overlap_size=settings.chunking.overlap_size,
        min_chunk_size=settings.chunking.min_chunk_size,
        section_based=settings.chunking.section_based,
    )
    return HybridIndexer(chunker, embeddings, opensearch)
