"""Task functions for the arxiv_paper_ingestion DAG.

Imports from src/ happen inside the functions: Docling is slow to import, and Airflow re-reads
this file every few seconds to look for changes.
"""

import asyncio
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# arXiv publishes papers one to four days after they are submitted (longest over a weekend),
# so asking for yesterday's papers often returns nothing.
DAYS_BACK = 3


def setup_environment() -> None:
    """Fail early if the database is unreachable or the services cannot be created."""
    import src.models  # noqa: F401  registers Paper so make_database() creates its table
    from src.db.factory import make_database
    from src.services.arxiv.factory import make_arxiv_client
    from src.services.pdf_parser.factory import make_pdf_parser_service

    database = make_database()  # connects and creates missing tables
    database.teardown()
    make_arxiv_client()
    make_pdf_parser_service()
    logger.info("Database, arXiv client and PDF parser are ready")


def fetch_daily_papers(ds: str, params: dict, **_) -> dict:
    """Fetch one day of papers, parse their PDFs and store everything in PostgreSQL."""
    target_date = params["target_date"]
    if not target_date:
        target_date = (datetime.strptime(ds, "%Y-%m-%d") - timedelta(days=DAYS_BACK)).strftime("%Y%m%d")

    logger.info(f"Fetching up to {params['max_results']} papers submitted on {target_date}")
    results = asyncio.run(_run_pipeline(target_date, params["max_results"]))
    results["target_date"] = target_date

    if results["papers_fetched"] and not results["papers_stored"]:
        raise RuntimeError(f"Fetched {results['papers_fetched']} papers but stored none: {results['errors']}")

    return results  # Airflow passes this to the next task through XCom


async def _run_pipeline(target_date: str, max_results: int) -> dict:
    from src.db.factory import make_database
    from src.services.arxiv.factory import make_arxiv_client
    from src.services.metadata_fetcher import make_metadata_fetcher
    from src.services.pdf_parser.factory import make_pdf_parser_service

    database = make_database()
    try:
        fetcher = make_metadata_fetcher(make_arxiv_client(), make_pdf_parser_service())
        with database.get_session() as session:
            return await fetcher.fetch_and_process_papers(
                max_results=max_results,
                from_date=target_date,
                to_date=target_date,
                db_session=session,
            )
    finally:
        database.teardown()


def generate_daily_report(ti, **_) -> None:
    """Log a summary of the run, including every paper that failed."""
    results = ti.xcom_pull(task_ids="fetch_daily_papers")

    logger.info("=== DAILY ARXIV REPORT ===")
    logger.info(f"Submission date: {results['target_date']}")
    logger.info(f"Papers fetched:  {results['papers_fetched']}")
    logger.info(f"PDFs downloaded: {results['pdfs_downloaded']}")
    logger.info(f"PDFs parsed:     {results['pdfs_parsed']}")
    logger.info(f"Papers stored:   {results['papers_stored']}")
    logger.info(f"Time taken:      {results['processing_time']:.0f}s")
    for error in results["errors"]:
        logger.warning(f"Problem: {error}")
