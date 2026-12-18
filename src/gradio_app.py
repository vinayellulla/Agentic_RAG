"""Web page for asking questions about the papers.

It does no search or LLM work itself: it sends the question to the /stream endpoint
of the API and shows the answer while it is being written.
"""

import json
import logging
import os
from typing import Any, AsyncIterator, Dict, List, Optional

import gradio as gr
import httpx

logger = logging.getLogger(__name__)

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")
DEFAULT_MODEL = "openai/gpt-oss-120b"
# Groq models to pick from. The dropdown also accepts any other Groq model name typed in.
# Groq retires models often: see https://console.groq.com/docs/models
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
MAX_TOP_K = 5  # the API accepts at most 5 chunks
SOURCES_SHOWN = 3
TIMEOUT_SECONDS = 60.0


async def stream_response(
    query: str,
    top_k: int = 3,
    use_hybrid: bool = True,
    model: str = DEFAULT_MODEL,
    categories: str = "",
) -> AsyncIterator[str]:
    """Ask the API and yield the answer as Markdown, longer each time a new piece of text arrives."""
    if not query.strip():
        yield "Please enter a question."
        return

    payload = {
        "query": query.strip(),
        "top_k": int(top_k),
        "use_hybrid": use_hybrid,
        "model": model or DEFAULT_MODEL,
        "categories": parse_categories(categories),
    }

    answer = ""
    metadata: Dict[str, Any] = {}
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            async with client.stream("POST", f"{API_BASE_URL}/stream", json=payload) as response:
                if response.status_code != 200:
                    await response.aread()
                    yield f"**Error:** {_error_message(response)}"
                    return

                async for line in response.aiter_lines():
                    event = _parse_event(line)
                    if event is None:
                        continue
                    if "error" in event:
                        yield f"**Error:** {event['error']}"
                        return
                    if "sources" in event:
                        metadata = event
                    elif "chunk" in event:
                        answer += event["chunk"]
                        yield format_answer(answer, metadata)
                    elif event.get("done"):
                        yield format_answer(event.get("answer") or answer, metadata)
                        return
    except httpx.RequestError as e:
        yield f"**Connection error:** {e!r}\n\nMake sure the API is running at {API_BASE_URL}"
        return

    # The stream ended without a "done" event, for example because the server stopped
    if answer:
        yield format_answer(answer, metadata) + "\n\n*The answer may be incomplete.*"
    else:
        yield "**Error:** the API ended the answer without sending any text."


def parse_categories(text: str) -> Optional[List[str]]:
    """Turn "cs.AI, cs.LG" into ["cs.AI", "cs.LG"]. None (all categories) when empty."""
    categories = [category.strip() for category in (text or "").split(",") if category.strip()]
    return categories or None


def format_answer(answer: str, metadata: Dict[str, Any]) -> str:
    """The answer followed by how it was found and links to the papers used."""
    if not metadata:
        return answer

    sources = metadata.get("sources", [])
    lines = [
        answer,
        "",
        "---",
        f"**Search mode:** {metadata.get('search_mode', 'unknown')} · "
        f"**Chunks used:** {metadata.get('chunks_used', 0)}",
    ]
    if sources:
        lines.append(f"**Sources ({len(sources)} {'paper' if len(sources) == 1 else 'papers'}):**")
        for i, source in enumerate(sources[:SOURCES_SHOWN], 1):
            lines.append(f"{i}. [{source.rstrip('/').split('/')[-1]}]({source})")
        if len(sources) > SOURCES_SHOWN:
            lines.append(f"\n... and {len(sources) - SOURCES_SHOWN} more")
    return "\n".join(lines)


def _parse_event(line: str) -> Optional[Dict[str, Any]]:
    """Read one server-sent event line ("data: {...}"). None for empty or unreadable lines."""
    if not line.startswith("data: "):
        return None
    try:
        return json.loads(line[len("data: "):])
    except json.JSONDecodeError:
        logger.warning(f"Skipping an unreadable line from the API: {line!r}")
        return None


def _error_message(response: httpx.Response) -> str:
    """The "detail" FastAPI sends with an error, or the status code when there is none."""
    try:
        detail = response.json().get("detail")
    except (json.JSONDecodeError, AttributeError):
        detail = None
    if isinstance(detail, list):  # a validation error (422) lists every wrong field
        detail = "; ".join(item.get("msg", str(item)) for item in detail)
    return f"{detail} (status {response.status_code})" if detail else f"the API returned status {response.status_code}"


def create_gradio_interface() -> gr.Blocks:
    """Build the page: a question box, advanced options, the answer and some examples."""
    # analytics_enabled=False: don't send usage statistics to Gradio
    with gr.Blocks(title="arXiv Paper Curator - RAG Chat", analytics_enabled=False) as interface:
        gr.Markdown(
            """
            # arXiv Paper Curator - RAG Chat
            Ask questions about the AI and machine learning papers from arXiv that are stored here.
            The answer is written from the best matching parts of the papers, with links to them.
            """
        )

        with gr.Row():
            with gr.Column(scale=3):
                query_input = gr.Textbox(
                    label="Your question",
                    placeholder="What are transformers in machine learning?",
                    lines=2,
                    max_lines=5,
                )
            with gr.Column(scale=1):
                submit_btn = gr.Button("Ask", variant="primary", size="lg")

        with gr.Accordion("Advanced options", open=False):
            top_k = gr.Slider(
                minimum=1,
                maximum=MAX_TOP_K,
                value=3,
                step=1,
                label="Number of chunks to use",
                info="More chunks give the model more context, but make the answer slower",
            )
            use_hybrid = gr.Checkbox(
                value=True,
                label="Hybrid search (keywords + embeddings)",
                info="Usually finds better chunks than keyword search alone",
            )
            model_choice = gr.Dropdown(
                choices=MODELS,
                value=DEFAULT_MODEL,
                allow_custom_value=True,
                label="Groq model",
                info="You can also type the name of another Groq model",
            )
            categories = gr.Textbox(
                label="arXiv categories (optional)",
                placeholder="cs.AI, cs.LG",
                info="Comma-separated. Leave empty to search all categories",
            )

        response_output = gr.Markdown(value="Ask a question to get started!", min_height=300)

        inputs = [query_input, top_k, use_hybrid, model_choice, categories]
        gr.Examples(
            examples=[
                ["What are transformers in machine learning?", 3, True, DEFAULT_MODEL, ""],
                ["How do large language models use retrieval?", 5, True, DEFAULT_MODEL, "cs.AI, cs.LG"],
                ["What is the attention mechanism in deep learning?", 4, False, DEFAULT_MODEL, "cs.AI"],
                ["Explain reinforcement learning algorithms", 3, True, DEFAULT_MODEL, "cs.LG"],
            ],
            inputs=inputs,
        )

        # The button and the Enter key both ask the question
        submit_btn.click(fn=stream_response, inputs=inputs, outputs=response_output)
        query_input.submit(fn=stream_response, inputs=inputs, outputs=response_output)

        gr.Markdown(f"---\nThe API must be running at `{API_BASE_URL}` for this page to work.")

    return interface


def main() -> None:
    """Start the page on http://localhost:7861."""
    logging.basicConfig(level=logging.INFO)
    logger.info(f"Starting the Gradio page, API at {API_BASE_URL}")
    create_gradio_interface().launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("GRADIO_PORT", "7861")),
        theme=gr.themes.Soft(),
        show_error=True,
    )


if __name__ == "__main__":
    main()
