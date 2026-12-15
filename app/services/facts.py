"""Report facts for one or more months: every number the insights report may use, computed with pandas.

The facts object is the only thing the LLM sees, and the number validator checks the
narrative against it.
"""

import calendar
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


def month_name(month: str) -> str:
    """'2026-11' -> 'November 2026'."""
    return f"{calendar.month_name[int(month[5:])]} {month[:4]}"


def period_name(months: list[str]) -> str:
    """['2026-10', '2026-11'] -> 'October and November 2026'; 3+ consecutive -> 'May to November 2026'."""
    if len(months) == 1:
        return month_name(months[0])
    if len(months) >= 3 and all(previous_month(b) == a for a, b in zip(months, months[1:])):
        first = month_name(months[0]) if months[0][:4] != months[-1][:4] else calendar.month_name[int(months[0][5:])]
        return f"{first} to {month_name(months[-1])}"
    if len({m[:4] for m in months}) == 1:
        names = [calendar.month_name[int(m[5:])] for m in months]
        return f"{', '.join(names[:-1])} and {names[-1]} {months[0][:4]}"
    names = [month_name(m) for m in months]
    return f"{', '.join(names[:-1])} and {names[-1]}"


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


def month_anomalies(session: Session, user_id: int, months: list[str]) -> list[dict[str, Any]]:
    """The user's undismissed anomalies of these months with their evidence numbers."""
    rows = session.exec(select(Anomaly).where(Anomaly.user_id == user_id, col(Anomaly.month).in_(months),
                                              col(Anomaly.dismissed).is_(False))
                        .order_by(col(Anomaly.score).desc())).all()
    return [{"id": a.id, "type": a.type, "severity": a.severity.value, **json.loads(a.details_json)} for a in rows]


def totals(cur: pd.DataFrame) -> dict[str, Any]:
    """Income, other money in, spending, net and savings rate of some transactions."""
    income = float(cur.loc[(cur["amount"] > 0) & (cur["category"] == "Income"), "amount"].sum())
    other_in = float(cur.loc[(cur["amount"] > 0) & (cur["category"] != "Income"), "amount"].sum())
    spend = float(_spending(cur)["spend"].sum())
    return {
        "transactions": int(len(cur)),
        "needs_review": int(cur["needs_review"].sum()),
        "income": _money(income),
        "other_money_in": _money(other_in),
        "spending": _money(spend),
        "net": _money(income + other_in - spend),
        "savings_rate_pct": _pct(income + other_in - spend, income + other_in),
    }


def _change_vs_previous(df: pd.DataFrame, month: str) -> dict[str, Any]:
    prev_month = previous_month(month)
    spend = float(_spending(df[df["month"] == month])["spend"].sum())
    prev_spend = float(_spending(df[df["month"] == prev_month])["spend"].sum())
    return {
        "previous_month": prev_month,
        "previous_month_name": month_name(prev_month),
        "previous_month_spending": _money(prev_spend),
        "spending_change_pct": _pct(spend - prev_spend, prev_spend) if prev_spend else None,
    }


def build_facts(session: Session, user_id: int, months: str | list[str], s: Settings | None = None) -> dict[str, Any]:
    """Build the facts JSON for one month ('2026-11') or several (['2026-10', '2026-11']).

    One month also compares with the month before; several add a per-month breakdown.
    Raises ValueError if the months have no transactions.
    """
    s = s or get_settings()
    months = sorted({months} if isinstance(months, str) else set(months))
    df = load_frame(session, user_id)
    cur = df[df["month"].isin(months)]
    if cur.empty:
        raise ValueError(f"no transactions in {', '.join(months)}")
    currency = (session.exec(select(Transaction.currency).where(Transaction.user_id == user_id).limit(1)).first()
                or s.default_currency)
    t = totals(cur)
    facts: dict[str, Any] = {"period": period_name(months), "months": months, "currency": currency, **t}
    if len(months) == 1:
        facts = {"month": months[0], **facts, **_change_vs_previous(df, months[0])}
        prev = df[df["month"] == facts["previous_month"]]
        cats = by_category(cur, prev, t["spending"])
    else:
        facts["by_month"] = [
            {"month": m, "month_name": month_name(m), **totals(df[df["month"] == m]),
             # vs the calendar month before, which may not be in the selection: say which one
             "spending_change_pct": (c := _change_vs_previous(df, m))["spending_change_pct"],
             "change_compared_with": c["previous_month_name"]}
            for m in months
        ]
        # no single "previous month" for a multi-month period: totals and shares only
        cats = [{k: v for k, v in c.items() if k in ("category", "total", "share_pct")}
                for c in by_category(cur, cur.iloc[0:0], t["spending"])]
    merchants = top_merchants(cur)
    return {
        **facts,
        # rankings are computed here too, so the model never has to work out "largest" itself
        "largest_category": cats[0]["category"] if cats else None,
        "top_merchant": merchants[0]["merchant"] if merchants else None,
        "by_category": cats,
        "top_merchants": merchants,
        "recurring": recurring(df, months[-1], s),  # as of the latest month in the period
        "anomalies": month_anomalies(session, user_id, months),
    }
