from src.config import get_settings

from .client import ArxivClient

def make_arxiv_client() -> ArxivClient:
    """
    Factory function to create an arXiv client instance.

    :returns: An instance of the arXiv client
    :rtype: ArxivClient
    """

    # get settings from centralized config

    settings = get_settings()

    # create arxiv client with explicit settings
    client  = ArxivClient(settings=settings.arxiv)

    return client 


