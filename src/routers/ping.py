import logging 

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

logger = logging.getLogger(__name__)

router = APIRouter()


def check_postgres(request: Request) -> bool:

    try: 
        with request.app.state.database.get_session() as session:
            session.execute(text("SELECT 1"))
        return True

    except Exception:
        logger.warning("Postgres health check failed", exc_info=True)
        return False


def check_opensearch(request: Request)-> bool:
    try:
        return bool(request.app.state.opensearch.ping())
    except Exception:
        logger.warning("OpenSearch health check failed", exc_info=True)
        return False



@router.get("/health")


def health(request: Request):
    services ={
        "postgres": "up" if check_postgres(request) else "down",
        "opensearch": "up" if check_opensearch(request) else "down",
    }
    healthy = all(status == "up" for status in services.values())

    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": "ok" if healthy else "degraded", "services": services},
    )
