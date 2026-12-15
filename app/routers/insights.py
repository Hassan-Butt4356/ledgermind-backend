"""Insight reports for one month or several: generate in the background, read with the facts."""

import json

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlmodel import Session, select

from app.db import get_engine, get_session
from app.models import Insight, JobStatus
from app.routers.stats import summary
from app.routers.transactions import month_bounds
from app.schemas import InsightOut
from app.services import insights

router = APIRouter(prefix="/insights", tags=["insights"])


def to_out(ins: Insight) -> InsightOut:
    """Stored insight -> API model."""
    return InsightOut(month=ins.month, status=ins.status.value, narrative=ins.narrative, validated=ins.validated, rejected_for=ins.rejected_for,
                      model=ins.model, facts=json.loads(ins.facts_json), error=ins.error, created_at=ins.created_at)


DEFAULT_MONTHS = 2  # no months selected: report on the latest two


def resolve_period(session: Session, months: list[str]) -> str:
    """Validate the months and return the report key; none selected = the latest DEFAULT_MONTHS with data."""
    for m in months:
        month_bounds(m)
    if not months:
        months = summary(session, None)["months"][-DEFAULT_MONTHS:]
        if not months:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no transactions yet; import a statement first")
    return insights.period_key(months)


def _generate(month: str) -> None:
    with Session(get_engine()) as session:
        try:
            insights.generate_insight(session, month)
        except Exception as exc:  # noqa: BLE001 - record any failure on the row
            session.rollback()
            ins = session.exec(select(Insight).where(Insight.month == month)).one()
            ins.status, ins.error = JobStatus.failed, f"{type(exc).__name__}: {exc}"
            session.add(ins)
            session.commit()


@router.post("", response_model=InsightOut, status_code=status.HTTP_202_ACCEPTED)
def create_for_months(
    background: BackgroundTasks,
    months: list[str] = Query([], description="YYYY-MM, repeatable; none = the latest 2 months"),
    sync: bool = Query(False, description="generate before responding (slow on CPU)"),
    session: Session = Depends(get_session),
) -> InsightOut:
    """Report on the selected months together. Poll GET /insights/{month} with the returned key."""
    return create(resolve_period(session, months), background, sync, session)


@router.post("/{month}", response_model=InsightOut, status_code=status.HTTP_202_ACCEPTED)
def create(
    month: str, background: BackgroundTasks,
    sync: bool = Query(False, description="generate before responding (slow on CPU)"),
    session: Session = Depends(get_session),
) -> InsightOut:
    """Build facts and generate the validated narrative for a month or a key like 2026-10,2026-11.
    Poll GET /insights/{month} for the result."""
    month = resolve_period(session, month.split(","))
    ins = insights.mark_running(session, month)
    if sync:
        _generate(month)
        session.refresh(ins)
    else:
        background.add_task(_generate, month)
    return to_out(ins)


@router.get("/{month}", response_model=InsightOut)
def get(month: str, session: Session = Depends(get_session)) -> InsightOut:
    """Report plus the facts it was written from (a month, or a key like 2026-10,2026-11)."""
    month = resolve_period(session, month.split(","))
    ins = session.exec(select(Insight).where(Insight.month == month)).first()
    if ins is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no report for {month}; POST /insights/{month} first")
    return to_out(ins)
