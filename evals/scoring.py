"""How the evals count right and wrong. Only plain Python here, so it is easy to test."""

from typing import Any, Dict, List, Optional


def paper_rank(hits: List[Dict[str, Any]], arxiv_id: str) -> Optional[int]:
    """Position of the first chunk of the right paper, starting at 1. None if it was not found."""
    for rank, hit in enumerate(hits, start=1):
        if hit["arxiv_id"] == arxiv_id:
            return rank
    return None


def evidence_rank(hits: List[Dict[str, Any]], arxiv_id: str, evidence: List[str]) -> Optional[int]:
    """Position of the first chunk of the right paper that contains the answer. None if it was not found.

    :param evidence: Phrases that show the answer is in the chunk. One of them is enough
    """
    for rank, hit in enumerate(hits, start=1):
        if hit["arxiv_id"] == arxiv_id and has_evidence(hit["chunk_text"], evidence):
            return rank
    return None


def has_evidence(text: str, evidence: List[str]) -> bool:
    return any(phrase.lower() in text.lower() for phrase in evidence)


def count_within(ranks: List[Optional[int]], limit: int) -> int:
    """How many questions have their result in the first `limit` positions."""
    return sum(1 for rank in ranks if rank is not None and rank <= limit)


def as_score(right: int, total: int) -> str:
    """For example "27/30 (90%)". The counts are shown because a percentage of few questions can mislead."""
    return f"{right}/{total} ({right / total:.0%})" if total else "0/0"
