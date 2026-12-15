"""Chart data for the dashboard."""

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlmodel import Session, select

from app.config import get_settings
from app.db import get_session
from app.models import Transaction
from app.routers.auth import uid
from app.routers.transactions import month_bounds
from app.services.anomalies import load_frame

router = APIRouter(prefix="/stats", tags=["stats"])


def summary(session: Session, user_id: int, month: str | None) -> dict[str, Any]:
    """The user's months, spend by category for `month` (default: latest) and the monthly trend."""
    df = load_frame(session, user_id)
    months = sorted(df["month"].unique().tolist())
    currency = (session.exec(select(Transaction.currency).where(Transaction.user_id == user_id).limit(1)).first()
                or get_settings().default_currency)
    if not months:
        return {"months": [], "month": None, "currency": currency, "by_category": [], "trend": [], "totals": None}
    month = month or months[-1]
    out = df[df["amount"] < 0].assign(category=lambda d: d["category"].fillna("Uncategorized"))
    cur = out[out["month"] == month]
    by_cat = cur.groupby("category")["spend"].sum().sort_values(ascending=False)
    trend = []
    for m in months:
        mdf = df[df["month"] == m]
        trend.append({"month": m, "spending": round(float(-mdf.loc[mdf["amount"] < 0, "amount"].sum()), 2),
                      "income": round(float(mdf.loc[mdf["amount"] > 0, "amount"].sum()), 2)})
    cur_all = df[df["month"] == month]
    return {
        "months": months,
        "month": month,
        "currency": currency,
        "by_category": [{"category": c, "total": round(float(v), 2)} for c, v in by_cat.items()],
        "trend": trend,
        "totals": {
            "income": round(float(cur_all.loc[cur_all["amount"] > 0, "amount"].sum()), 2),
            "spending": round(float(cur["spend"].sum()), 2),
            "transactions": int(len(cur_all)),
            "needs_review": int(cur_all["needs_review"].sum()),
        },
    }


@router.get("/summary")
def get_summary(month: str | None = Query(None, description="YYYY-MM; default latest"),
                session: Session = Depends(get_session), user_id: int = Depends(uid)) -> dict[str, Any]:
    """Spend by category and month-over-month trend."""
    if month:
        month_bounds(month)
    return summary(session, user_id, month)
