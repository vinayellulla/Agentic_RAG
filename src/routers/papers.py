from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query

from src.dependencies import SessionDep
from src.repositories.paper import PaperRepository
from src.schemas.arxiv.paper import PaperResponse, PaperSearchResponse

router = APIRouter(prefix="/papers", tags=["papers"])


@router.get("/")
def list_papers(
    db: SessionDep,
    limit: Annotated[int, Query(ge=1, le=100, description="Number of papers to return")] = 10,
    offset: Annotated[int, Query(ge=0, description="Number of papers to skip")] = 0,
) -> PaperSearchResponse:
    """List stored papers, newest first."""
    repo = PaperRepository(db)
    papers = repo.get_all(limit=limit, offset=offset)

    return PaperSearchResponse(
        papers=[PaperResponse.model_validate(paper) for paper in papers],
        total=repo.get_count(),
    )


@router.get("/{arxiv_id}")
def get_paper(
    db: SessionDep,
    arxiv_id: Annotated[
        str,
        Path(pattern=r"^\d{4}\.\d{4,5}(v\d+)?$", description="arXiv ID as stored, including the version, e.g. 2401.00001v1"),
    ],
) -> PaperResponse:
    """Get one stored paper by its arXiv ID."""
    paper = PaperRepository(db).get_by_arxiv_id(arxiv_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    return PaperResponse.model_validate(paper)
