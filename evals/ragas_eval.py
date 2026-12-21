"""Score the agent's final answers with RAGAS, with an LLM as the judge.

    uv run --group evals python -m evals.ragas_eval

The other evals check search and the agent's yes/no decisions. This one checks what the user gets:
for each question in questions.json that has a "reference" answer, the real agent answers it, and RAGAS scores:

    faithfulness        Is every claim in the answer backed by the chunks? (catches made-up facts)
    answer_relevancy    Does the answer respond to the question?
    context_precision   Are the chunks that help ranked above the ones that do not?
    context_recall      Do the chunks hold everything the reference answer says?

Needs OpenSearch with the papers, JINA_API_KEY and GROQ_API_KEY. About 12 Groq requests per question.
The result is saved in evals/results/ragas.json. Nothing is written to the database, the cache or LangSmith.
"""

import argparse
import asyncio
import json
import logging
import re
from statistics import mean
from typing import Any, Awaitable, Callable, Dict, List, Optional

import groq
import openai
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from evals.judges import DEFAULT_FAITHFULNESS_JUDGE_MODEL, DEFAULT_JUDGE_MODEL, JinaJudgeEmbeddings, make_judge_llm
from evals.run import EVALS_DIR, LONGEST_WAIT, print_summary
from src.config import LangSmithSettings, get_settings
from src.schemas.api.ask import AskRequest
from src.services.agents.factory import make_agentic_rag_service
from src.services.embeddings.factory import make_embeddings_service
from src.services.groq.factory import make_groq_client
from src.services.opensearch.factory import make_opensearch_client
from src.services.tracing.client import TracingClient

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


MAX_WAITS = 5  # waits for one call. Groq's limit per minute clears within a minute, so more means something else is wrong
DEFAULT_WAIT = 30.0  # seconds, when Groq does not say how long to wait


class LimitReached(Exception):
    """Groq's limit stops the run: the daily limit, or a limit that waiting did not clear."""


async def main() -> None:
    parser = argparse.ArgumentParser(description="Score the agent's answers with RAGAS")
    parser.add_argument("--judge", default=DEFAULT_JUDGE_MODEL, help=f"Groq model that judges (default {DEFAULT_JUDGE_MODEL})")
    parser.add_argument(
        "--faithfulness-judge",
        default=DEFAULT_FAITHFULNESS_JUDGE_MODEL,
        help=f"Groq model that judges faithfulness, which needs long replies (default {DEFAULT_FAITHFULNESS_JUDGE_MODEL})",
    )
    parser.add_argument("--limit", type=int, help="Score only the first N questions, to try it out cheaply")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    settings = get_settings()
    api_key = settings.groq.api_key.get_secret_value()
    embeddings = make_embeddings_service(settings)
    if not api_key:
        raise SystemExit("GROQ_API_KEY is not set")
    if embeddings is None:
        raise SystemExit("JINA_API_KEY is not set")

    questions = [item for item in json.loads((EVALS_DIR / "questions.json").read_text())["search"] if "reference" in item]
    questions = questions[: args.limit]

    agent = make_agentic_rag_service(
        opensearch=make_opensearch_client(),
        embeddings=embeddings,
        groq=make_groq_client(settings),
        tracing_client=TracingClient(LangSmithSettings(tracing=False)),  # keep eval runs out of LangSmith
        settings=settings,
    )
    llm = make_judge_llm(api_key, args.judge)
    metrics = {
        "faithfulness": Faithfulness(llm=make_judge_llm(api_key, args.faithfulness_judge)),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=JinaJudgeEmbeddings(embeddings)),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }

    try:
        result = await eval_answers(questions, agent, metrics)
    finally:
        await embeddings.close()
    result["judges"] = {"faithfulness": args.faithfulness_judge, "the others": args.judge}

    path = EVALS_DIR / "results" / "ragas.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print_summary(result)
    print(f"\nEvery question: {path}")


async def eval_answers(questions: List[Dict[str, Any]], agent: Any, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Let the agent answer each question, then score the answer with every metric."""
    details = []
    stopped = None
    for number, item in enumerate(questions, start=1):
        print(f"{number}/{len(questions)}: {item['question']}", flush=True)
        try:
            details.append(await eval_one(item, agent, metrics))
        except LimitReached as e:
            stopped = f"Groq's limit stopped the run after {len(details)} of {len(questions)} questions: {e}"
            break
    return {"summary": summarize(details), "stopped": stopped, "details": details}


async def eval_one(item: Dict[str, Any], agent: Any, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Answer one question with the agent and score it.

    A metric that fails gets None and the error, so one bad reply from the judge does not end the run.

    :raises LimitReached: Stops the whole run
    """
    question = item["question"]
    detail: Dict[str, Any] = {"question": question, "style": item["style"], "reference": item["reference"]}
    try:
        state = await with_retries(lambda: agent.run(AskRequest(query=question)))
    except LimitReached:
        raise
    except Exception as e:
        return {**detail, "error": f"The agent failed: {e!r}", "scores": {name: None for name in METRICS}}

    contexts = [chunk["chunk_text"] for chunk in state["chunks"]]
    detail.update(
        answer=state["answer"],
        arxiv_ids=[chunk["arxiv_id"] for chunk in state["chunks"]],
        reasoning_steps=state["reasoning_steps"],
        scores={},
        errors={},
    )
    if not contexts:
        # Refused by the guardrail, or nothing found: there is nothing to judge the answer against
        detail["error"] = "The agent used no chunks"
        detail["scores"] = {name: None for name in METRICS}
        return detail

    inputs = {
        "faithfulness": dict(user_input=question, response=state["answer"], retrieved_contexts=contexts),
        "answer_relevancy": dict(user_input=question, response=state["answer"]),
        "context_precision": dict(user_input=question, reference=item["reference"], retrieved_contexts=contexts),
        "context_recall": dict(user_input=question, reference=item["reference"], retrieved_contexts=contexts),
    }
    for name in METRICS:
        try:
            result = await with_retries(lambda: metrics[name].ascore(**inputs[name]))
            detail["scores"][name] = round(float(result.value), 3)
        except LimitReached:
            raise
        except Exception as e:  # the judge's reply had the wrong format, or the API failed
            detail["scores"][name] = None
            detail["errors"][name] = repr(e)
    return detail


async def with_retries(call: Callable[[], Awaitable[Any]]) -> Any:
    """Run the call, and run it again after a wait when Groq's limit per minute was reached.

    The clients already try again a few times, but only briefly. Groq's limit of tokens per minute can need longer.

    :raises LimitReached: At the daily limit, or when waiting did not help
    """
    for attempt in range(MAX_WAITS + 1):
        try:
            return await call()
        except Exception as e:
            limit = find_rate_limit(e)
            if limit is None:
                raise
            message = str(limit)
            wait = retry_after(limit)
            # "Request too large": the request asks for more than the limit allows, so waiting never helps
            give_up = "per day" in message or "Request too large" in message
            if give_up or wait > LONGEST_WAIT or attempt == MAX_WAITS:
                raise LimitReached(message) from e
            await asyncio.sleep(wait + 1)


def find_rate_limit(error: BaseException) -> Optional[Exception]:
    """The rate limit error that caused this error, or None when it was something else.

    Libraries wrap errors in their own (RAGAS, instructor, our GroqException), so look through the whole chain.
    """
    seen = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (groq.RateLimitError, openai.RateLimitError)):
            return current
        current = current.__cause__ or current.__context__
    return None


def retry_after(limit: Any) -> float:
    """Seconds Groq asks to wait: from the "retry-after" header, or from its message ("try again in 1m2.5s")."""
    header = limit.response.headers.get("retry-after")
    if header:
        return float(header)
    found = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(limit))
    if found:
        return 60 * int(found.group(1) or 0) + float(found.group(2))
    return DEFAULT_WAIT


def summarize(details: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """The average of each metric, over the questions it could score."""
    summary = {}
    for name in METRICS:
        scores = [d["scores"][name] for d in details if d["scores"].get(name) is not None]
        summary[name] = {
            "average": f"{mean(scores):.2f}" if scores else "-",
            "scored": f"{len(scores)}/{len(details)}",
        }
    return summary


if __name__ == "__main__":
    asyncio.run(main())
