import logging
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Union

import groq
from pydantic import ValidationError

from src.config import Settings
from src.exceptions import GroqConnectionError, GroqException, GroqRateLimitError, GroqTimeoutError
from src.schemas.groq import RAGResponse

from .prompts import build_messages

logger = logging.getLogger(__name__)

# A plain text prompt, or a list of chat messages
Prompt = Union[str, List[Dict[str, str]]]


class GroqClient:
    """Client for generating text with LLMs hosted by Groq."""

    def __init__(self, settings: Settings):
        self.default_model = settings.groq.default_model
        self.temperature = settings.groq.temperature
        self.max_tokens = settings.groq.max_tokens
        self.client = groq.AsyncGroq(
            api_key=settings.groq.api_key.get_secret_value(),
            timeout=settings.groq.timeout_seconds,
            max_retries=1,
        )

    async def close(self) -> None:
        """Close the connections to Groq."""
        await self.client.close()

    async def health_check(self) -> Dict[str, Any]:
        """Check that Groq can be reached and accepts the API key. Uses no tokens.

        :raises GroqException: If it does not
        """
        models = await self.list_models()
        return {"status": "healthy", "message": "Groq API is reachable", "models_available": len(models)}

    async def list_models(self) -> List[Dict[str, Any]]:
        """List the models available to this API key. The model name is in "id"."""
        try:
            response = await self.client.models.list()
        except groq.GroqError as e:
            raise _to_our_exception(e) from e
        return [model.model_dump() for model in response.data]

    async def generate(self, model: Optional[str], prompt: Prompt, **kwargs: Any) -> Dict[str, Any]:
        """Generate a complete answer.

        :param model: Groq model, or None for the default one from the settings
        :param prompt: Text, or a list of chat messages
        :param kwargs: Other Groq parameters, such as temperature
        :returns: The text in "response", and token counts and latency in "usage_metadata"
        """
        params = self._build_params(prompt, model, kwargs)
        logger.info(f"Sending request to Groq: model={params['model']}")

        start = time.perf_counter()
        try:
            completion = await self.client.chat.completions.create(**params)
        except groq.GroqError as e:
            raise _to_our_exception(e) from e

        choice = completion.choices[0]
        if choice.finish_reason == "length":
            logger.warning("The answer was cut off because it reached max_tokens")

        return {
            "model": completion.model,
            "response": choice.message.content or "",
            "done": True,
            "usage_metadata": _usage_metadata(completion.usage, start),
        }

    async def generate_stream(
        self, model: Optional[str], prompt: Prompt, **kwargs: Any
    ) -> AsyncIterator[Dict[str, Any]]:
        """Generate an answer piece by piece. Takes the same parameters as generate.

        :returns: Pieces of text as {"response": "...", "done": False}. The last item has "done": True,
            no text, and the "usage_metadata"
        """
        params = self._build_params(prompt, model, kwargs)
        logger.info(f"Starting streaming generation: model={params['model']}")

        start = time.perf_counter()
        usage = None
        try:
            async with await self.client.chat.completions.create(**params, stream=True) as stream:
                async for chunk in stream:
                    if chunk.x_groq and chunk.x_groq.usage:
                        usage = chunk.x_groq.usage
                    if not chunk.choices:
                        continue
                    if chunk.choices[0].finish_reason == "length":
                        logger.warning("The answer was cut off because it reached max_tokens")
                    text = chunk.choices[0].delta.content
                    if text:
                        yield {"response": text, "done": False}
        except groq.GroqError as e:
            raise _to_our_exception(e) from e

        yield {"response": "", "done": True, "usage_metadata": _usage_metadata(usage, start)}

    async def generate_rag_answer(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        model: Optional[str] = None,
        use_structured_output: bool = False,
    ) -> Dict[str, Any]:
        """Answer a question from the chunks found by search.

        :param query: The user's question
        :param chunks: Chunks found by search
        :param model: Groq model, the default one from the settings when left out
        :param use_structured_output: Let the LLM also return its confidence and the papers it used.
            Needs a model that supports JSON schemas, such as gpt-oss
        :returns: "answer", "sources" (PDF links), "confidence", "citations" (arXiv IDs)
            and "usage_metadata"
        """
        kwargs: Dict[str, Any] = {}
        if use_structured_output:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "rag_response", "strict": True, "schema": RAGResponse.model_json_schema()},
            }

        result = await self.generate(model, build_messages(query, chunks), **kwargs)
        text = result["response"]
        if not text:
            raise GroqException("Groq returned an empty answer")

        sources = build_sources(chunks)
        if use_structured_output:
            try:
                parsed = RAGResponse.model_validate_json(text)
            except ValidationError as e:
                raise GroqException("Groq returned an answer in the wrong format") from e
            return {**parsed.model_dump(), "sources": sources, "usage_metadata": result["usage_metadata"]}

        return {
            "answer": text,
            "sources": sources,
            "confidence": "medium",
            "citations": list(dict.fromkeys(chunk["arxiv_id"] for chunk in chunks)),
            "usage_metadata": result["usage_metadata"],
        }

    async def generate_rag_answer_stream(
        self, query: str, chunks: List[Dict[str, Any]], model: Optional[str] = None
    ) -> AsyncIterator[Dict[str, Any]]:
        """Answer a question from the chunks found by search, piece by piece. See generate_stream."""
        async for piece in self.generate_stream(model, build_messages(query, chunks)):
            yield piece

    def _build_params(self, prompt: Prompt, model: Optional[str], extra: Dict[str, Any]) -> Dict[str, Any]:
        """Combine the prompt, the settings and extra parameters. Extra parameters win."""
        model = model or self.default_model
        params: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
        }
        if model.startswith("openai/gpt-oss"):
            # Other models may reject these. Think briefly, and return only the final answer
            params.update(reasoning_effort="low", include_reasoning=False)
        return {**params, **extra}


def _to_our_exception(error: groq.GroqError) -> GroqException:
    """Translate an error of the Groq library into one of ours."""
    # The timeout error is a kind of connection error, so it has to be checked first
    if isinstance(error, groq.APITimeoutError):
        return GroqTimeoutError(f"Groq took too long to answer: {error}")
    if isinstance(error, groq.APIConnectionError):
        return GroqConnectionError(f"Cannot connect to Groq: {error}")
    if isinstance(error, groq.RateLimitError):
        return GroqRateLimitError(f"Groq rate limit reached: {error}")
    return GroqException(f"Groq request failed: {error}")


def _usage_metadata(usage: Any, start: float) -> Dict[str, Any]:
    """Token counts reported by Groq, and the time since start."""
    metadata: Dict[str, Any] = {"latency_ms": round((time.perf_counter() - start) * 1000, 2)}
    if usage:
        metadata.update(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )
    return metadata


def build_sources(chunks: List[Dict[str, Any]]) -> List[str]:
    """PDF links of the papers the chunks come from, without duplicates or version numbers."""
    ids = [re.sub(r"v\d+$", "", chunk["arxiv_id"]) for chunk in chunks]
    return [f"https://arxiv.org/pdf/{arxiv_id}.pdf" for arxiv_id in dict.fromkeys(ids)]
