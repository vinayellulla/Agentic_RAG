import logging
from typing import Optional

import redis.asyncio as redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from src.config import Settings, get_settings
from src.services.cache.client import CacheClient

logger = logging.getLogger(__name__)


async def make_redis_client(settings: Settings) -> redis.Redis:
    """Connect to Redis and check that it answers.

    :raises redis.RedisError: When Redis cannot be reached
    """
    config = settings.redis
    client = redis.Redis(
        host=config.host,
        port=config.port,
        password=config.password or None,
        db=config.db,
        decode_responses=config.decode_responses,
        socket_timeout=config.socket_timeout,
        socket_connect_timeout=config.socket_connect_timeout,
        # No retries: with retries, a stopped Redis made every request wait ~25 s. A cache is
        # not worth waiting for: on any error, the question is just answered without it
        retry=Retry(NoBackoff(), retries=0),
    )
    try:
        await client.ping()
    except redis.RedisError:
        await client.aclose()
        raise
    logger.info(f"Connected to Redis at {config.host}:{config.port}")
    return client


async def make_cache_client(settings: Optional[Settings] = None) -> Optional[CacheClient]:
    """Create the answer cache.

    :returns: The cache, or None when Redis cannot be reached. The API then works without
        a cache, the same way it works without Groq when GROQ_API_KEY is not set.
    """
    settings = settings or get_settings()
    try:
        redis_client = await make_redis_client(settings)
    except redis.RedisError as e:
        logger.warning(f"Redis is unavailable at {settings.redis.host}:{settings.redis.port}, answers are not cached: {e}")
        return None
    return CacheClient(redis_client, settings.redis)
