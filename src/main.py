from contextlib import asynccontextmanager
from fastapi import FastAPI
from opensearchpy import OpenSearch
from sqlalchemy import create_engine

from sqlalchemy.orm import sessionmaker          # new
import src.models                                # new: registers Paper on Base
from src.db.base import Base                     # new

from src.config import get_settings
from src.routers import ping


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    app.state.settings = settings
    app.state.engine = create_engine(
        settings.postgres_database_url,
        pool_size=settings.postgres_pool_size,
        echo=settings.postgres_echo_sql,
        pool_pre_ping=True
    )

    app.state.session_factory = sessionmaker(bind=app.state.engine, expire_on_commit=False)  
    Base.metadata.create_all(app.state.engine)

    app.state.opensearch = OpenSearch(hosts=[settings.opensearch.host])
    
    yield


    app.state.engine.dispose()
    app.state.opensearch.close()


app = FastAPI(title="arxiv-paper-curator", lifespan=lifespan)
app.include_router(ping.router, prefix="/api/v1")



