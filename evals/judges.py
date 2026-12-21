"""Connects RAGAS to our stack: Groq is the judge LLM, and Jina makes the embeddings.

RAGAS calls OpenAI by default. These two functions give it our services instead.
"""

import asyncio
from typing import Any, Dict, List

from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory

from src.services.embeddings.jina_client import JinaEmbeddingsClient

# A different family from the model that writes the answers (openai/gpt-oss-120b):
# a model grading its own answers tends to be too kind to them
DEFAULT_JUDGE_MODEL = "qwen/qwen3.8-27b"

# Faithfulness lists every claim in the answer and then a verdict with a reason for each. For our long answers
# that is more than Qwen may write on Groq's free tier (see JUDGE_MAX_TOKENS). gpt-oss has no such limit,
# and the small one is still a different model from the one that writes the answers
DEFAULT_FAITHFULNESS_JUDGE_MODEL = "openai/gpt-oss-20b"

# Groq also speaks the OpenAI API. RAGAS only accepts an OpenAI client, so it reaches Groq through this address
GROQ_OPENAI_URL = "https://api.groq.com/openai/v1"

# The client waits and tries again when the limit per minute is reached. Each wait follows Groq's "retry-after"
JUDGE_RETRIES = 6

# Groq's free tier lets the Qwen judge write only 1000 tokens per minute, and refuses any request that asks
# for more. The judge replies in short JSON without thinking first, so this is enough for the short metrics
JUDGE_MAX_TOKENS = 800
# gpt-oss has no such limit. Its thinking counts too, so leave room for it
GPT_OSS_MAX_TOKENS = 4096


def make_judge_llm(api_key: str, model: str = DEFAULT_JUDGE_MODEL) -> Any:
    """Create the LLM that RAGAS uses to judge the answers."""
    client = AsyncOpenAI(api_key=api_key, base_url=GROQ_OPENAI_URL, max_retries=JUDGE_RETRIES)
    options: Dict[str, Any] = {"max_tokens": JUDGE_MAX_TOKENS}
    if model.startswith("openai/gpt-oss"):
        options = {"max_tokens": GPT_OSS_MAX_TOKENS, "reasoning_effort": "low"}  # think briefly
    # temperature 0: the same answer should get the same score
    return llm_factory(model, client=client, temperature=0, **options)


class JinaJudgeEmbeddings(BaseRagasEmbedding):
    """Lets RAGAS use our Jina client. Only answer relevancy needs embeddings: it compares questions."""

    def __init__(self, client: JinaEmbeddingsClient):
        super().__init__()
        self.client = client

    async def aembed_text(self, text: str, **kwargs: Any) -> List[float]:
        # Both sides of the comparison are questions, so embed both as search queries
        return await self.client.embed_query(text)

    async def aembed_texts(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        # One after the other: Jina's free tier allows few requests at the same time
        return [await self.aembed_text(text) for text in texts]

    def embed_text(self, text: str, **kwargs: Any) -> List[float]:
        """RAGAS needs this method to exist. The eval is async and only calls aembed_text."""
        return asyncio.run(self.aembed_text(text))
