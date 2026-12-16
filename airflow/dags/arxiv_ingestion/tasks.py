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


def index_papers_to_opensearch() -> dict:
    """Copy every paper in PostgreSQL to OpenSearch so it can be searched.

    Indexing all papers, not only today's, means a paper missed by a failed run is picked up by the next one.
    """
    from sqlalchemy import select

    from src.db.factory import make_database
    from src.models.paper import Paper
    from src.services.opensearch.factory import make_opensearch_client

    opensearch = make_opensearch_client()
    opensearch.create_papers_index()

    results = {"papers_indexed": 0, "errors": []}
    database = make_database()
    try:
        with database.get_session() as session:
            # Papers include their full text, so load 100 at a time
            papers = session.scalars(select(Paper).execution_options(yield_per=100))
            for batch in papers.partitions():
                batch_results = opensearch.index_papers(batch)
                results["papers_indexed"] += batch_results["indexed"]
                results["errors"] += batch_results["errors"]
    finally:
        database.teardown()

    if results["errors"] and not results["papers_indexed"]:
        raise RuntimeError(f"No papers could be indexed: {results['errors']}")

    return results


def index_chunks_to_opensearch() -> dict:
    """Split papers into chunks, embed them and store them for hybrid search. Unchanged papers are skipped."""
    return asyncio.run(_index_chunks())


async def _index_chunks() -> dict:
    from sqlalchemy import select

    from src.config import get_settings
    from src.db.factory import make_database
    from src.models.paper import Paper
    from src.services.embeddings.factory import make_embeddings_service
    from src.services.indexing.factory import make_hybrid_indexer
    from src.services.opensearch.factory import make_opensearch_client

    settings = get_settings()
    embeddings = make_embeddings_service(settings)
    if embeddings is None:
        # Keyword search over whole papers still works, so do not fail the run
        message = "JINA_API_KEY is not set, so no chunks were indexed"
        return {"papers_indexed": 0, "papers_unchanged": 0, "chunks_indexed": 0, "errors": [message]}

    opensearch = make_opensearch_client()
    opensearch.setup_indices()

    database = make_database()
    try:
        with database.get_session() as session:
            # Papers include their full text, so load 100 at a time
            papers = session.scalars(select(Paper).execution_options(yield_per=100))
            results = await make_hybrid_indexer(settings, embeddings, opensearch).index_papers(papers)
    finally:
        await embeddings.close()
        database.teardown()

    if results["errors"] and not results["papers_indexed"] and not results["papers_unchanged"]:
        raise RuntimeError(f"No chunks could be indexed: {results['errors']}")

    return results


def generate_daily_report(ti, **_) -> None:
    """Log a summary of the run, including every paper that failed."""
    results = ti.xcom_pull(task_ids="fetch_daily_papers")
    index_results = ti.xcom_pull(task_ids="index_papers_to_opensearch")
    chunk_results = ti.xcom_pull(task_ids="index_chunks_to_opensearch")

    logger.info("=== DAILY ARXIV REPORT ===")
    logger.info(f"Submission date: {results['target_date']}")
    logger.info(f"Papers fetched:  {results['papers_fetched']}")
    logger.info(f"PDFs downloaded: {results['pdfs_downloaded']}")
    logger.info(f"PDFs parsed:     {results['pdfs_parsed']}")
    logger.info(f"Papers stored:   {results['papers_stored']}")
    logger.info(f"Searchable now:  {index_results['papers_indexed']} (all papers)")
    logger.info(f"Chunks added:    {chunk_results['chunks_indexed']} (from {chunk_results['papers_indexed']} papers)")
    logger.info(f"Fetch time:      {results['processing_time']:.0f}s")
    for error in results["errors"] + index_results["errors"] + chunk_results["errors"]:
        logger.warning(f"Problem: {error}")
