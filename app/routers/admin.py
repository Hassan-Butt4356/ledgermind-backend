"""Admin-only views across all accounts (ADMIN_EMAILS)."""

from fastapi import APIRouter, Depends, Query
from sqlmodel import Session

from app.config import get_settings
from app.db import get_session
from app.routers.auth import admin_user
from app.schemas import LlmOverview
from app.services import usage

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(admin_user)])


@router.get("/llm", response_model=LlmOverview)
def llm_overview(days: int = Query(30, ge=1, le=365), session: Session = Depends(get_session)) -> LlmOverview:
    """LLM calls, latency, tokens, failures and answer quality for every account over the last `days` days."""
    return usage.overview(session, get_settings(), days)
