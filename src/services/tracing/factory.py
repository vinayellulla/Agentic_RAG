from typing import Optional

from src.config import Settings, get_settings
from src.services.tracing.client import TracingClient


def make_tracing_client(settings: Optional[Settings] = None) -> TracingClient:
    """Create the tracing client. Call it once, at startup: it turns LangSmith on or off for the whole app.

    :returns: The client, which does nothing when tracing is off (check `.enabled`)
    """
    return TracingClient((settings or get_settings()).langsmith)
