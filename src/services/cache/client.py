import hashlib
import json
import logging
import time
from typing import Optional

import redis.asyncio as redis
from pydantic import ValidationError

from src.config import RedisSettings
from src.schemas.api.ask import AskRequest, AskResponse

logger = logging.getLogger(__name__)

# Change the version when AskResponse changes, so answers saved in the old format are not read
KEY_PREFIX = "rag:answer:v1:"
# After a Redis error, skip the cache for this long instead of waiting for a timeout on every request
PAUSE_AFTER_ERROR_SECONDS = 30


class CacheClient:
    """Saves answers in Redis, so asking the exact same question again is answered instantly.

    "Exact" means the same question and the same options (model, top_k, hybrid, categories).
    Differences in spaces and upper/lower case in the question do not matter.
    Saved answers expire after `ttl_hours`, so newly indexed papers are used eventually.

    Cache errors are logged, never raised: without Redis, questions are just answered the slow way.
    After an error the cache is paused for PAUSE_AFTER_ERROR_SECONDS, then tried again.
    """

    def __init__(self, redis_client: redis.Redis, settings: RedisSettings):
        self.redis = redis_client
        self.ttl_seconds = settings.ttl_hours * 3600
        self._paused_until = 0.0  # time.monotonic() value

    async def find_cached_response(self, request: AskRequest) -> Optional[AskResponse]:
        """The saved answer to this request, or None when there is none (or Redis fails)."""
        if self._is_paused():
            return None
        key = make_cache_key(request)
        try:
            saved = await self.redis.get(key)
        except redis.RedisError as e:
            self._pause(f"Could not read the cache, answering without it: {e}")
            return None

        if saved is None:
            return None
        try:
            response = AskResponse.model_validate_json(saved)
        except ValidationError:
            # Saved in an older format, or damaged: treat it as missing, the new answer overwrites it
            logger.warning(f"Ignoring an unreadable answer in the cache ({key})")
            return None
        logger.info(f"Cache hit ({key})")
        return response

    async def store_response(self, request: AskRequest, response: AskResponse) -> bool:
        """Save the answer to this request. Returns False when Redis fails."""
        if self._is_paused():
            return False
        key = make_cache_key(request)
        try:
            await self.redis.set(key, response.model_dump_json(), ex=self.ttl_seconds)
        except redis.RedisError as e:
            self._pause(f"Could not save the answer in the cache: {e}")
            return False
        logger.info(f"Saved the answer in the cache ({key}, expires in {self.ttl_seconds // 3600} h)")
        return True

    async def close(self) -> None:
        await self.redis.aclose()

    def _is_paused(self) -> bool:
        return time.monotonic() < self._paused_until

    def _pause(self, message: str) -> None:
        self._paused_until = time.monotonic() + PAUSE_AFTER_ERROR_SECONDS
        logger.warning(f"{message}. Skipping the cache for {PAUSE_AFTER_ERROR_SECONDS} s")


def make_cache_key(request: AskRequest) -> str:
    """The Redis key for a request: a hash of the normalized question and every option that changes the answer."""
    key_data = {
        "query": " ".join(request.query.split()).casefold(),  # "What  is X? " == "what is x?"
        "model": request.model,
        "top_k": request.top_k,
        "use_hybrid": request.use_hybrid,
        "categories": sorted(request.categories or []),
    }
    digest = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
    return KEY_PREFIX + digest[:32]
