"""Insight reports for one month or several: generate in the background, read with the facts."""

import json
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlmodel import Session

from app.db import get_engine, get_session
from app.routers.auth import uid
from app.models import Insight, JobStatus
from app.routers.stats import summary
from app.routers.transactions import month_bounds
from app.schemas import InsightOut
from app.services import insights
from app.services.notifications import notify

router = APIRouter(prefix="/insights", tags=["insights"])


def to_out(ins: Insight) -> InsightOut:
    """Stored insight -> API model."""
    return InsightOut(month=ins.month, status=ins.status.value, narrative=ins.narrative, validated=ins.validated, rejected_for=ins.rejected_for,
                      model=ins.model, facts=json.loads(ins.facts_json), error=ins.error, created_at=ins.created_at)


DEFAULT_MONTHS = 2  # no months selected: report on the latest two


def resolve_period(session: Session, user_id: int, months: list[str]) -> str:
    """Validate the months and return the report key; none selected = the latest DEFAULT_MONTHS with data."""
    for m in months:
        month_bounds(m)
    if not months:
        months = summary(session, user_id, None)["months"][-DEFAULT_MONTHS:]
        if not months:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no transactions yet; import a statement first")
    return insights.period_key(months)


def period_label(key: str) -> str:
    """'2026-10,2026-11' -> 'October 2026 to November 2026'."""
    names = [datetime.strptime(m, "%Y-%m").strftime("%B %Y") for m in key.split(",")]
    return names[0] if len(names) == 1 else f"{names[0]} to {names[-1]}"


def _generate(user_id: int, month: str) -> None:
    link, label = f"/reports?months={month}", period_label(month)
    with Session(get_engine()) as session:
        try:
            ins = insights.generate_insight(session, user_id, month)
            body = "Fact check passed." if ins.validated else "The AI drafts failed the fact check; showing the template report."
            notify(session, user_id, "report_ready", f"Your report for {label} is ready", body, link)
        except Exception as exc:  # noqa: BLE001 - record any failure on the row
            session.rollback()
            ins = insights.get_insight(session, user_id, month)
            assert ins is not None
            ins.status, ins.error = JobStatus.failed, f"{type(exc).__name__}: {exc}"
            session.add(ins)
            session.commit()
            notify(session, user_id, "report_failed", f"Your report for {label} failed", ins.error[:200], link)


@router.post("", response_model=InsightOut, status_code=status.HTTP_202_ACCEPTED)
def create_for_months(
    background: BackgroundTasks,
    months: list[str] = Query([], description="YYYY-MM, repeatable; none = the latest 2 months"),
    sync: bool = Query(False, description="generate before responding (slow on CPU)"),
    session: Session = Depends(get_session),
    user_id: int = Depends(uid),
) -> InsightOut:
    """Report on the selected months together. Poll GET /insights/{month} with the returned key."""
    return create(resolve_period(session, user_id, months), background, sync, session, user_id)


@router.post("/{month}", response_model=InsightOut, status_code=status.HTTP_202_ACCEPTED)
def create(
    month: str, background: BackgroundTasks,
    sync: bool = Query(False, description="generate before responding (slow on CPU)"),
    session: Session = Depends(get_session),
    user_id: int = Depends(uid),
) -> InsightOut:
    """Build facts and generate the validated narrative for a month or a key like 2026-10,2026-11.
    Poll GET /insights/{month} for the result."""
    month = resolve_period(session, user_id, month.split(","))
    ins = insights.mark_running(session, user_id, month)
    if sync:
        _generate(user_id, month)
        session.refresh(ins)
    else:
        background.add_task(_generate, user_id, month)
    return to_out(ins)


@router.get("/{month}", response_model=InsightOut)
def get(month: str, session: Session = Depends(get_session), user_id: int = Depends(uid)) -> InsightOut:
    """Report plus the facts it was written from (a month, or a key like 2026-10,2026-11)."""
    month = resolve_period(session, user_id, month.split(","))
    ins = insights.get_insight(session, user_id, month)
    if ins is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no report for {month}; POST /insights/{month} first")
    return to_out(ins)
