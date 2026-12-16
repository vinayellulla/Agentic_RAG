from typing import Optional

from src.config import Settings, get_settings

from .jina_client import JinaEmbeddingsClient


def make_embeddings_service(settings: Optional[Settings] = None) -> Optional[JinaEmbeddingsClient]:
    """Create the embeddings client, or return None when there is no API key (search then uses keywords only)."""
    api_key = (settings or get_settings()).jina_api_key.get_secret_value()
    return JinaEmbeddingsClient(api_key) if api_key else None
