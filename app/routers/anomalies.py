"""Anomaly endpoints: run detectors, list flags, dismiss as expected."""

import json

from fastapi import APIRouter, Depends, Query, status
from sqlmodel import Session, col, select

from app.db import get_session
from app.routers.auth import get_owned, uid
from app.models import AllowList, Anomaly
from app.routers.transactions import month_bounds
from app.schemas import AllowListOut, AnomalyOut, AnomalyPatch
from app.config import get_settings
from app.services import anomalies, insights

router = APIRouter(prefix="/anomalies", tags=["anomalies"])
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def to_out(a: Anomaly) -> AnomalyOut:
    """Stored anomaly -> API model (details parsed)."""
    details = json.loads(a.details_json)
    return AnomalyOut(
        id=a.id or 0, transaction_id=a.transaction_id, month=a.month, type=a.type, severity=a.severity.value,
        score=a.score, details=details, dismissed=a.dismissed,
        explanation=a.explanation, model=a.model,
        rule_text=insights.template_explanation({"type": a.type, **details}, get_settings().default_currency),
    )


def sort_key(a: AnomalyOut) -> tuple[int, float]:
    """Most severe first."""
    return SEVERITY_ORDER.get(a.severity, 3), -a.score


@router.post("/run", response_model=list[AnomalyOut])
def run(month: str = Query(..., description="YYYY-MM"), session: Session = Depends(get_session),
        user_id: int = Depends(uid)) -> list[AnomalyOut]:
    """Run all detectors for the month and return the new flags."""
    month_bounds(month)
    return sorted((to_out(a) for a in anomalies.run_detectors(session, user_id, month)), key=sort_key)


@router.get("", response_model=list[AnomalyOut])
def list_anomalies(
    month: str = Query(..., description="YYYY-MM"),
    include_dismissed: bool = False,
    session: Session = Depends(get_session),
    user_id: int = Depends(uid),
) -> list[AnomalyOut]:
    """Flagged items for a month, most severe first."""
    month_bounds(month)
    stmt = select(Anomaly).where(Anomaly.user_id == user_id, Anomaly.month == month)
    if not include_dismissed:
        stmt = stmt.where(col(Anomaly.dismissed).is_(False))
    return sorted((to_out(a) for a in session.exec(stmt).all()), key=sort_key)


@router.patch("/{anomaly_id}", response_model=AnomalyOut)
def patch(anomaly_id: int, body: AnomalyPatch, session: Session = Depends(get_session),
          user_id: int = Depends(uid)) -> AnomalyOut:
    """Dismiss as expected; the merchant (or surging category) goes on the allow-list."""
    a = get_owned(session, Anomaly, anomaly_id, user_id, "anomaly")
    if body.dismissed and not a.dismissed:
        anomalies.dismiss(session, a, allow=body.allow)
    elif not body.dismissed and a.dismissed:
        anomalies.undismiss(session, a)  # also removes the allow-list entries it created
    session.refresh(a)
    return to_out(a)


@router.get("/allowlist", response_model=list[AllowListOut])
def list_allowlist(session: Session = Depends(get_session), user_id: int = Depends(uid)) -> list[AllowList]:
    """Merchants (and month-scoped categories) that detectors skip for this user."""
    return list(session.exec(select(AllowList).where(AllowList.user_id == user_id).order_by(col(AllowList.id))).all())


@router.delete("/allowlist/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_allowlist(entry_id: int, session: Session = Depends(get_session), user_id: int = Depends(uid)) -> None:
    """Remove an allow-list entry (and un-dismiss the anomaly that created it)."""
    entry = get_owned(session, AllowList, entry_id, user_id, "allow-list entry")
    anomalies.remove_allow(session, entry)
