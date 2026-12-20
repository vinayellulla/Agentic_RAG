"""Measure how good the system is, with questions whose correct result is known (questions.json).

    uv run python -m evals.run search      Does search find the right paper and passage? Does not use Groq
    uv run python -m evals.run decisions   Are the agent's guardrail and grading right? 40 Groq requests

Needs OpenSearch with the papers named in questions.json, JINA_API_KEY, and for "decisions" also GROQ_API_KEY.
Every result is saved in evals/results/. Nothing is written to the database, the cache or LangSmith.
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Type

import groq
from pydantic import BaseModel

from evals.scoring import as_score, count_within, evidence_rank, has_evidence, paper_rank
from src.config import get_settings
from src.services.agents.factory import make_fast_llm
from src.services.agents.models import GradeResult, GuardrailResult
from src.services.agents.prompts import build_grade_messages, build_guardrail_messages
from src.services.embeddings.factory import make_embeddings_service
from src.services.opensearch.client import HYBRID_CANDIDATES
from src.services.opensearch.factory import make_opensearch_client

EVALS_DIR = Path(__file__).parent
MODES = ["bm25", "vector", "hybrid"]
TOP_K = 3  # the default of /ask and /ask-agentic
SEARCH_SIZE = 5  # the most a request may ask for
GRADED_QUESTIONS = 10  # Groq's free tier allows few requests per day
LONGEST_WAIT = 120  # seconds. Groq asks for a longer wait when the daily limit is reached


async def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the quality of search and of the agent's decisions")
    parser.add_argument("eval", choices=["search", "decisions"])
    name = parser.parse_args().eval
    logging.basicConfig(level=logging.WARNING)

    questions = json.loads((EVALS_DIR / "questions.json").read_text())
    opensearch = make_opensearch_client()
    embeddings = make_embeddings_service(get_settings())
    if embeddings is None:
        raise SystemExit("JINA_API_KEY is not set")
    if name == "decisions" and not get_settings().groq.api_key.get_secret_value():
        raise SystemExit("GROQ_API_KEY is not set")

    try:
        check_questions(questions["search"], opensearch)
        if name == "search":
            result = await eval_search(questions["search"], opensearch, embeddings)
        else:
            result = await eval_decisions(questions, opensearch, embeddings, make_fast_llm(get_settings()))
    finally:
        await embeddings.close()

    path = EVALS_DIR / "results" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print_summary(result)
    print(f"\nEvery question: {path}")


def check_questions(questions: List[Dict[str, Any]], opensearch: Any) -> None:
    """Stop if an expected answer is not in the index: search would be blamed for a missing paper."""
    for item in questions:
        chunks = opensearch.get_chunks_by_paper(item["arxiv_id"])
        if not any(has_evidence(chunk["chunk_text"], item["evidence"]) for chunk in chunks):
            raise SystemExit(f"The answer to \"{item['question']}\" is not in the index (paper {item['arxiv_id']})")


async def eval_search(questions: List[Dict[str, Any]], opensearch: Any, embeddings: Any) -> Dict[str, Any]:
    """Compare keyword, vector and hybrid search on the same questions."""
    details = []
    for item in questions:
        # Not embed_query_or_none: when Jina fails, it would quietly compare keyword search with itself
        embedding = await embeddings.embed_query(item["question"])
        hits = {
            "bm25": opensearch.search_unified(item["question"], size=SEARCH_SIZE)["hits"],
            # Vector search is approximate, and misses good chunks when asked for only a few.
            # So ask for as many as hybrid search does, and keep the first ones
            "vector": opensearch.search_chunks_vector(embedding, size=HYBRID_CANDIDATES)["hits"][:SEARCH_SIZE],
            "hybrid": opensearch.search_unified(item["question"], embedding, size=SEARCH_SIZE)["hits"],
        }
        ranks = {
            mode: {
                "paper": paper_rank(hits[mode], item["arxiv_id"]),
                "passage": evidence_rank(hits[mode], item["arxiv_id"], item["evidence"]),
            }
            for mode in MODES
        }
        details.append({"question": item["question"], "style": item["style"], "ranks": ranks})

    summary = {}
    for style in ["all", "exact", "reworded"]:
        chosen = [detail for detail in details if style in ("all", detail["style"])]
        for mode in MODES:
            papers = [detail["ranks"][mode]["paper"] for detail in chosen]
            passages = [detail["ranks"][mode]["passage"] for detail in chosen]
            summary[f"{style}, {mode}"] = {
                "right paper first": as_score(count_within(papers, 1), len(chosen)),
                f"right paper in top {TOP_K}": as_score(count_within(papers, TOP_K), len(chosen)),
                f"right passage in top {TOP_K}": as_score(count_within(passages, TOP_K), len(chosen)),
            }
    return {"summary": summary, "details": details}


async def eval_decisions(
    questions: Dict[str, Any], opensearch: Any, embeddings: Any, fast_llm: Any
) -> Dict[str, Any]:
    """Compare the agent's decisions with the correct ones. Uses the agent's own model and prompts."""
    cases = [("guardrail", question, True, build_guardrail_messages(question)) for question in questions["in_scope"]]
    cases += [
        ("guardrail", question, False, build_guardrail_messages(question)) for question in questions["out_of_scope"]
    ]

    async def find(question: str) -> List[Dict[str, Any]]:
        embedding = await embeddings.embed_query(question)
        return opensearch.search_unified(question, embedding, size=TOP_K)["hits"]

    # Only results that really contain the answer have a certain correct grade
    relevant = []
    for item in questions["search"]:
        chunks = await find(item["question"])
        if evidence_rank(chunks, item["arxiv_id"], item["evidence"]):
            relevant.append(("grading", item["question"], True, build_grade_messages(item["question"], chunks)))
    step = max(1, len(relevant) // GRADED_QUESTIONS)  # spread over the list, to get both styles of question
    cases += relevant[::step][:GRADED_QUESTIONS]
    for question in questions["not_in_papers"]:
        cases.append(("grading", question, False, build_grade_messages(question, await find(question))))

    details = []
    stopped = None
    for number, (check, question, expected, messages) in enumerate(cases, start=1):
        print(f"{number}/{len(cases)} {check}: {question}", flush=True)
        try:
            reply = await ask_llm(fast_llm, GuardrailResult if check == "guardrail" else GradeResult, messages)
        except groq.RateLimitError:
            stopped = f"Groq's daily limit was reached after {len(details)} of {len(cases)} questions"
            break
        except (groq.GroqError, ValueError) as e:
            # The agent lets the question through here. That is not a decision, so do not count it as one
            details.append({"check": check, "question": question, "expected": expected, "got": None, "reason": repr(e)})
            continue
        got = reply.in_scope if check == "guardrail" else reply.relevant
        details.append({"check": check, "question": question, "expected": expected, "got": got, "reason": reply.reason})

    summary = {}
    for check, yes, no in [("guardrail", "accepts", "refuses"), ("grading", "accepts", "rejects")]:
        for expected, label in [(True, f"{yes} good"), (False, f"{no} bad")]:
            chosen = [d for d in details if d["check"] == check and d["expected"] is expected]
            right = sum(d["got"] is expected for d in chosen)
            failed = sum(d["got"] is None for d in chosen)
            summary[f"{check}, {label}"] = {"right": as_score(right, len(chosen)), "no reply": str(failed)}
    return {"summary": summary, "stopped": stopped, "model": fast_llm.model_name, "details": details}


async def ask_llm(fast_llm: Any, schema: Type[BaseModel], messages: List[Dict[str, str]]) -> Any:
    """Ask for one decision, and wait when Groq's limit per minute is reached.

    :raises groq.RateLimitError: When the daily limit is reached
    """
    llm = fast_llm.with_structured_output(schema, method="json_schema", strict=True)
    while True:
        try:
            return await llm.ainvoke(messages)
        except groq.RateLimitError as e:
            wait = float(e.response.headers.get("retry-after", LONGEST_WAIT + 1))
            if wait > LONGEST_WAIT:
                raise
            await asyncio.sleep(wait + 1)


def print_summary(result: Dict[str, Any]) -> None:
    rows = result["summary"]
    columns = list(next(iter(rows.values())))
    print("\n" + " " * 28 + "".join(f"{column:<28}" for column in columns))
    for name, scores in rows.items():
        print(f"{name:<28}" + "".join(f"{scores[column]:<28}" for column in columns))
    if result.get("stopped"):
        print(f"\nNOT COMPLETE: {result['stopped']}")


if __name__ == "__main__":
    asyncio.run(main())
