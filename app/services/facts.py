"""Monthly facts: every number the insights report may use, computed with pandas.

The facts object is the only thing the LLM sees, and the number validator checks the
narrative against it.
"""

import json
from typing import Any

import pandas as pd
from sqlmodel import Session, col, select

from app.config import Settings, get_settings
from app.models import Anomaly, Transaction
from app.services.anomalies import load_frame, recurring_merchants

TOP_MERCHANTS = 5


def _money(x: float) -> float:
    return round(float(x), 2)


def _pct(part: float, whole: float) -> float | None:
    return round(part / whole * 100, 1) if whole else None


def previous_month(month: str) -> str:
    """'2026-01' -> '2025-12'."""
    y, m = int(month[:4]), int(month[5:])
    return f"{y - 1}-12" if m == 1 else f"{y}-{m - 1:02d}"


def _spending(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["amount"] < 0].copy()
    out["category"] = out["category"].fillna("Uncategorized")
    return out


def by_category(cur: pd.DataFrame, prev: pd.DataFrame, total_spend: float) -> list[dict[str, Any]]:
    """Spend per category with share of spending and change vs the previous month."""
    now = _spending(cur).groupby("category")["spend"].sum()
    before = _spending(prev).groupby("category")["spend"].sum()
    rows = []
    for cat, total in now.sort_values(ascending=False).items():
        p = float(before.get(cat, 0.0))
        rows.append({
            "category": cat, "total": _money(total), "share_pct": _pct(total, total_spend),
            "previous_month_total": _money(p), "change_pct": _pct(total - p, p) if p else None,
        })
    return rows


def top_merchants(cur: pd.DataFrame) -> list[dict[str, Any]]:
    """Top merchants by spend this month."""
    g = _spending(cur).groupby("merchant")["spend"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    return [{"merchant": m, "total": _money(r["sum"]), "transactions": int(r["count"])}
            for m, r in g.head(TOP_MERCHANTS).iterrows()]


def recurring(df: pd.DataFrame, month: str, s: Settings) -> dict[str, Any]:
    """Recurring charges (subscriptions, bills, rent) this month and their total."""
    items = [{"merchant": r["merchant"], "category": r["category"], "amount": r["amount"]}
             for r in recurring_merchants(df, month, s)]
    items.sort(key=lambda r: -r["amount"])
    return {"items": items, "monthly_total": _money(sum(r["amount"] for r in items)), "count": len(items)}


def month_anomalies(session: Session, month: str) -> list[dict[str, Any]]:
    """Undismissed anomalies with their evidence numbers."""
    rows = session.exec(select(Anomaly).where(Anomaly.month == month, col(Anomaly.dismissed).is_(False))
                        .order_by(col(Anomaly.score).desc())).all()
    return [{"id": a.id, "type": a.type, "severity": a.severity.value, **json.loads(a.details_json)} for a in rows]


def build_facts(session: Session, month: str, s: Settings | None = None) -> dict[str, Any]:
    """Build the facts JSON for `month`. Raises ValueError if the month has no transactions."""
    s = s or get_settings()
    df = load_frame(session)
    cur = df[df["month"] == month]
    if cur.empty:
        raise ValueError(f"no transactions in {month}")
    prev_month = previous_month(month)
    prev = df[df["month"] == prev_month]

    income = float(cur.loc[(cur["amount"] > 0) & (cur["category"] == "Income"), "amount"].sum())
    other_in = float(cur.loc[(cur["amount"] > 0) & (cur["category"] != "Income"), "amount"].sum())
    spend = float(_spending(cur)["spend"].sum())
    prev_spend = float(_spending(prev)["spend"].sum())
    currency = session.exec(select(Transaction.currency).limit(1)).first() or s.default_currency
    return {
        "month": month,
        "currency": currency,
        "transactions": int(len(cur)),
        "needs_review": int(cur["needs_review"].sum()),
        "income": _money(income),
        "other_money_in": _money(other_in),
        "spending": _money(spend),
        "net": _money(income + other_in - spend),
        "savings_rate_pct": _pct(income + other_in - spend, income + other_in),
        "previous_month": prev_month,
        "previous_month_spending": _money(prev_spend),
        "spending_change_pct": _pct(spend - prev_spend, prev_spend) if prev_spend else None,
        "by_category": by_category(cur, prev, spend),
        "top_merchants": top_merchants(cur),
        "recurring": recurring(df, month, s),
        "anomalies": month_anomalies(session, month),
    }
