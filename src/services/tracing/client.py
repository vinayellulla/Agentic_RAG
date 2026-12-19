import logging
from typing import Optional
from uuid import UUID

import langsmith

from src.config import LangSmithSettings

logger = logging.getLogger(__name__)


class TracingClient:
    """Turns LangSmith tracing on or off for the whole app, and sends the traces.

    Tracing is on only when LANGSMITH_TRACING is true and LANGSMITH_API_KEY is set.
    When it is off, every method still works and does nothing, so the rest of the
    code never has to check. Tracing errors are logged, never raised: a problem with
    LangSmith must not break answering a question.
    """

    def __init__(self, settings: LangSmithSettings):
        self.project = settings.project
        self.client: Optional[langsmith.Client] = None

        api_key = settings.api_key.get_secret_value()
        if settings.tracing and not api_key:
            logger.warning("LANGSMITH_TRACING is on but LANGSMITH_API_KEY is not set, tracing stays off")

        if settings.tracing and api_key:
            try:
                self.client = langsmith.Client(
                    api_url=settings.endpoint,
                    api_key=api_key,
                    # Traces are sent in the background. Log failures there instead of raising
                    tracing_error_callback=_log_tracing_error,
                )
            except Exception:
                logger.exception("Could not create the LangSmith client, tracing stays off")

        # langsmith.trace() everywhere in the app uses these settings
        langsmith.configure(client=self.client, enabled=self.enabled, project_name=self.project)
        if self.enabled:
            logger.info(f"LangSmith tracing is on, project={self.project}")
        else:
            logger.info("LangSmith tracing is off")

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def add_feedback(self, run_id: UUID | str, key: str, score: float, comment: Optional[str] = None) -> bool:
        """Attach a score to a trace, for example a user's rating of an answer.

        :param run_id: ID of the trace (the top run of a request)
        :param key: Name of the score, such as "user_rating" or "relevance"
        :param score: The value, for example between 0 and 1
        :returns: True if it was sent, False if tracing is off or sending failed
        """
        if not self.client:
            return False
        try:
            self.client.create_feedback(run_id, key=key, score=score, comment=comment)
            return True
        except Exception:
            logger.exception(f"Could not send feedback {key!r} for run {run_id}")
            return False

    def flush(self, timeout: float = 5.0) -> None:
        """Send the traces still waiting in the background queue. Waits at most `timeout` seconds."""
        if not self.client:
            return
        try:
            self.client.flush(timeout=timeout)
        except Exception:
            logger.exception("Could not send the last traces to LangSmith")

    def shutdown(self, timeout: float = 5.0) -> None:
        """Send the last traces and stop the background sender. Call once, when the app stops."""
        if not self.client:
            return
        self.flush(timeout)
        try:
            self.client.close(timeout=timeout)
        except Exception:
            logger.exception("Could not close the LangSmith client")


def _log_tracing_error(error: Exception) -> None:
    logger.warning(f"Could not send traces to LangSmith: {error!r}")
