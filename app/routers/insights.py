"""Monthly insight reports: generate in the background, read with the facts."""

import json

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlmodel import Session, select

from app.db import get_engine, get_session
from app.models import Insight, JobStatus
from app.routers.transactions import month_bounds
from app.schemas import InsightOut
from app.services import insights

router = APIRouter(prefix="/insights", tags=["insights"])


def to_out(ins: Insight) -> InsightOut:
    """Stored insight -> API model."""
    return InsightOut(month=ins.month, status=ins.status.value, narrative=ins.narrative, validated=ins.validated,
                      model=ins.model, facts=json.loads(ins.facts_json), error=ins.error, created_at=ins.created_at)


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


@router.post("/{month}", response_model=InsightOut, status_code=status.HTTP_202_ACCEPTED)
def create(
    month: str, background: BackgroundTasks,
    sync: bool = Query(False, description="generate before responding (slow on CPU)"),
    session: Session = Depends(get_session),
) -> InsightOut:
    """Build facts and generate the validated narrative. Poll GET /insights/{month} for the result."""
    month_bounds(month)
    ins = insights.mark_running(session, month)
    if sync:
        _generate(month)
        session.refresh(ins)
    else:
        background.add_task(_generate, month)
    return to_out(ins)


@router.get("/{month}", response_model=InsightOut)
def get(month: str, session: Session = Depends(get_session)) -> InsightOut:
    """Report plus the facts it was written from."""
    month_bounds(month)
    ins = session.exec(select(Insight).where(Insight.month == month)).first()
    if ins is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no report for {month}; POST /insights/{month} first")
    return to_out(ins)
