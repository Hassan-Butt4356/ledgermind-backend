"""FastAPI application: routers and startup checks."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.config import get_settings
from sqlmodel import Session

from app.db import fail_interrupted_jobs, get_engine, init_db
from app.routers import admin, anomalies, auth, health, imports, insights, notifications, stats, transactions
from app.services.llm import check_provider

logger = logging.getLogger("ledgermind")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Create tables, seed categories, and warn (not crash) if models are missing."""
    init_db()
    with Session(get_engine()) as session:
        if n := fail_interrupted_jobs(session):
            logger.warning("marked %d interrupted job(s) as failed", n)
    settings = get_settings()
    llm = await check_provider(settings)
    if not llm.reachable:
        logger.warning("Model provider %s unreachable at %s: %s", llm.provider, llm.base_url, llm.error)
    elif llm.missing_models:
        logger.warning("Models in .env not available: %s", ", ".join(llm.missing_models))
    yield


app = FastAPI(title="LedgerMind", version="0.1.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(imports.router)
app.include_router(transactions.router)
app.include_router(anomalies.router)
app.include_router(insights.router)
app.include_router(stats.router)
app.include_router(admin.router)
app.include_router(notifications.router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """API only: the web app is the separate ledgermind-frontend project."""
    return RedirectResponse("/docs")
