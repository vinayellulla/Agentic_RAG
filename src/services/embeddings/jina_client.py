"""Client for the Jina AI embeddings API (https://jina.ai/embeddings).

An embedding is a list of numbers describing what a text means. Texts with similar meanings get similar numbers.
"""

import asyncio
import logging
from typing import List, Optional

import httpx

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "jina-embeddings-v3"
EMBEDDING_DIMENSION = 1024  # must match the "embedding" field of the chunks index

BATCH_SIZE = 20
MAX_ATTEMPTS = 5


class EmbeddingsError(Exception):
    """Jina answered, but not with the embeddings that were asked for."""


class JinaEmbeddingsClient:
    def __init__(self, api_key: str, base_url: str = "https://api.jina.ai/v1", retry_delay: float = 10.0):
        self.retry_delay = retry_delay
        self.client = httpx.AsyncClient(base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=60.0)

    async def embed_passages(self, texts: List[str]) -> List[List[float]]:
        """Embed texts to be stored. Waits and tries again when the rate limit is reached."""
        embeddings = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            embeddings += await self._embed_with_retries(batch)
        return embeddings

    async def embed_query(self, query: str) -> List[float]:
        """Embed a search query. One quick attempt only, because a user is waiting."""
        return (await self._embed([query], task="retrieval.query", timeout=10.0))[0]

    async def _embed_with_retries(self, texts: List[str]) -> List[List[float]]:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return await self._embed(texts, task="retrieval.passage")
            except httpx.HTTPStatusError as e:
                # A wrong API key or bad request fails every time, so only retry temporary errors
                temporary = e.response.status_code == 429 or e.response.status_code >= 500
                if not temporary or attempt == MAX_ATTEMPTS:
                    raise
                problem = f"HTTP {e.response.status_code}"
            except httpx.TransportError as e:
                if attempt == MAX_ATTEMPTS:
                    raise
                problem = type(e).__name__

            delay = self.retry_delay * 2 ** (attempt - 1)  # 10s, 20s, 40s, 80s: the limit is per minute
            logger.warning(f"Jina request failed ({problem}), trying again in {delay:.0f}s")
            await asyncio.sleep(delay)

        raise AssertionError("unreachable")

    async def _embed(self, texts: List[str], task: str, timeout: float = 60.0) -> List[List[float]]:
        response = await self.client.post(
            "/embeddings",
            json={
                "model": EMBEDDING_MODEL,
                "task": task,  # Jina embeds questions and stored passages differently
                "dimensions": EMBEDDING_DIMENSION,
                "truncate": True,  # shorten a text that is over the model's limit instead of failing
                "input": texts,
            },
            timeout=timeout,
        )
        response.raise_for_status()

        try:
            items = sorted(response.json()["data"], key=lambda item: item["index"])
            embeddings = [item["embedding"] for item in items]
        except (ValueError, KeyError, TypeError) as e:
            raise EmbeddingsError("Jina sent a response in an unknown format") from e

        if len(embeddings) != len(texts):
            raise EmbeddingsError(f"Asked Jina for {len(texts)} embeddings, got {len(embeddings)}")
        return embeddings

    async def close(self) -> None:
        await self.client.aclose()


async def embed_query_or_none(client: Optional[JinaEmbeddingsClient], query: str) -> Optional[List[float]]:
    """Embed a search query, or return None when that is not possible (search then uses keywords only)."""
    if client is None:
        logger.warning("JINA_API_KEY is not set, using keyword search only")
        return None
    try:
        return await client.embed_query(query)
    except (httpx.HTTPError, EmbeddingsError) as e:
        logger.warning(f"Could not embed the query, using keyword search only: {e!r}")
        return None
