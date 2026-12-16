from datetime import datetime, timedelta

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

from arxiv_ingestion.tasks import (
    fetch_daily_papers,
    generate_daily_report,
    index_chunks_to_opensearch,
    index_papers_to_opensearch,
    setup_environment,
)

with DAG(
    dag_id="arxiv_paper_ingestion",
    description="Fetch, parse, store and index new arXiv papers every day",
    schedule="0 6 * * *",  # every day at 06:00 UTC
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "arxiv-curator", "retries": 2, "retry_delay": timedelta(minutes=5)},
    params={
        "max_results": Param(5, type="integer", minimum=1, maximum=100, description="Papers to fetch"),
        "target_date": Param(
            None,
            type=["null", "string"],
            pattern=r"^\d{8}$",
            description="Submission date as YYYYMMDD. Leave empty for the usual daily date.",
        ),
    },
    tags=["arxiv", "ingestion"],
) as dag:
    setup = PythonOperator(task_id="setup_environment", python_callable=setup_environment)

    fetch = PythonOperator(task_id="fetch_daily_papers", python_callable=fetch_daily_papers)

    index = PythonOperator(task_id="index_papers_to_opensearch", python_callable=index_papers_to_opensearch)

    index_chunks = PythonOperator(task_id="index_chunks_to_opensearch", python_callable=index_chunks_to_opensearch)

    report = PythonOperator(task_id="generate_daily_report", python_callable=generate_daily_report)

    cleanup = BashOperator(
        task_id="cleanup_old_pdfs",
        bash_command='find "$ARXIV__PDF_CACHE_DIR" -name "*.pdf" -type f -mtime +30 -print -delete',
    )

    setup >> fetch >> index >> index_chunks >> report >> cleanup
