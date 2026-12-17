from typing import Optional

from src.config import Settings, get_settings

from .client import GroqClient


def make_groq_client(settings: Optional[Settings] = None) -> Optional[GroqClient]:
    """Create the Groq client, or return None when there is no API key (questions then cannot be answered)."""
    settings = settings or get_settings()
    return GroqClient(settings) if settings.groq.api_key.get_secret_value() else None
