import logging
from typing import Optional

import langsmith

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


def make_tracing_client(settings: Optional[Settings] = None) -> Optional[langsmith.Client]:
    """Turn LangSmith tracing on or off for the whole app, depending on the settings.

    :returns: The LangSmith client, or None when tracing is off
    """
    config = (settings or get_settings()).langsmith
    api_key = config.api_key.get_secret_value()
    if config.tracing and not api_key:
        logger.warning("LANGSMITH_TRACING is on but LANGSMITH_API_KEY is not set, tracing stays off")

    if not (config.tracing and api_key):
        langsmith.configure(client=None, enabled=False)
        return None

    client = langsmith.Client(api_url=config.endpoint, api_key=api_key)
    langsmith.configure(client=client, enabled=True, project_name=config.project)
    logger.info(f"LangSmith tracing is on, project={config.project}")
    return client
