"""Deterministic anomaly detectors (no LLM) with severity scoring and an allow-list.

Detectors work on spending only (negative amounts, category not Income):

- amount_outlier: robust z-score per category over the trailing window
- duplicate_charge: same merchant and amount within DUPLICATE_WINDOW_HOURS
- subscription_price_hike: recurring merchant whose amount rises > PRICE_HIKE_PCT
- new_merchant_large: first-ever merchant above the category's percentile
- category_surge: month total > SURGE_RATIO x trailing average

Severity = normalised score x amount weight, bucketed with the SEVERITY_* cutoffs.
The amount weight is 0.5 + 0.5 x the amount's percentile rank among the month's spending.
"""

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from sqlmodel import Session, col, delete, select

from app.config import Settings, get_settings
from app.models import AllowList, Anomaly, Severity, Transaction
from app.taxonomy import BILL_CATEGORIES

SPEND_EXCLUDED = frozenset({"Income"})


@dataclass
class Flag:
    """A detector hit before it is stored."""

    type: str
    norm: float  # 0..1, how extreme within its detector
    amount: float  # money involved, for the severity weight
    transaction_id: int | None = None
    merchant: str | None = None
    category: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- data


def load_frame(session: Session, user_id: int) -> pd.DataFrame:
    """The user's transactions as a DataFrame with month and spend columns."""
    rows = session.exec(select(Transaction).where(Transaction.user_id == user_id)).all()
    df = pd.DataFrame(
        [{"id": t.id, "date": pd.Timestamp(t.date), "merchant": t.merchant_clean, "category": t.category,
          "amount": t.amount, "needs_review": t.needs_review} for t in rows],
        columns=["id", "date", "merchant", "category", "amount", "needs_review"],
    )
    df["date"] = pd.to_datetime(df["date"])  # keeps a datetime dtype even when empty
    df["month"] = df["date"].dt.strftime("%Y-%m")
    df["spend"] = -df["amount"]
    return df.sort_values(["date", "id"]).reset_index(drop=True)


def spend_only(df: pd.DataFrame) -> pd.DataFrame:
    """Money out with a known, non-income category."""
    mask = (df["amount"] < 0) & df["category"].notna() & ~df["category"].isin(SPEND_EXCLUDED)
    return df[mask]


def _robust_z(x: float, hist: np.ndarray) -> float | None:
    med = float(np.median(hist))
    mad = float(np.median(np.abs(hist - med)))
    return None if mad == 0 else (x - med) / (1.4826 * mad)


def _trailing(spend: pd.DataFrame, category: str, day: pd.Timestamp, days: int) -> np.ndarray:
    lo = day - pd.Timedelta(days=days)
    m = (spend["category"] == category) & (spend["date"] >= lo) & (spend["date"] < day)
    return spend.loc[m, "spend"].to_numpy(dtype=float)


def _row_details(r: pd.Series) -> dict[str, Any]:
    return {"merchant": r["merchant"], "category": r["category"], "date": r["date"].date().isoformat(),
            "amount": round(float(r["spend"]), 2)}


# --------------------------------------------------------------------------- detectors


def detect_amount_outliers(df: pd.DataFrame, month: str, s: Settings) -> list[Flag]:
    """Robust z-score > threshold vs the category's trailing window (needs min history, MAD > 0).

    Skipped in the first month of data (its history is the same few weeks) and for bill categories,
    whose merchants differ in size by design (a phone top-up vs an electricity bill); recurring bills
    are watched by the price-hike detector instead.
    """
    spend = spend_only(df)
    if df.empty or month <= df["month"].min():
        return []
    flags = []
    rows = spend[(spend["month"] == month) & ~spend["category"].isin(BILL_CATEGORIES)]
    for _, r in rows.iterrows():
        hist = _trailing(spend, r["category"], r["date"], s.anomaly_lookback_days)
        if len(hist) < s.anomaly_min_history:
            continue
        z = _robust_z(float(r["spend"]), hist)
        if z is not None and z > s.anomaly_z_threshold:
            flags.append(Flag("amount_outlier", min(1.0, z / (2 * s.anomaly_z_threshold)), float(r["spend"]),
                              int(r["id"]), r["merchant"], r["category"],
                              {**_row_details(r), "robust_z": round(z, 1), "category_median": round(float(np.median(hist)), 2),
                               "history_rows": len(hist)}))
    return flags


def detect_duplicates(df: pd.DataFrame, month: str, s: Settings) -> list[Flag]:
    """Same merchant and amount as an earlier charge within the window (flags the later one)."""
    spend = df[df["amount"] < 0]
    flags = []
    for _, r in spend[spend["month"] == month].iterrows():
        lo = r["date"] - pd.Timedelta(hours=s.duplicate_window_hours)
        earlier = spend[(spend["merchant"] == r["merchant"]) & (spend["amount"] == r["amount"])
                        & (spend["date"] >= lo) & (spend["date"] <= r["date"]) & (spend["id"] != r["id"])
                        & ((spend["date"] < r["date"]) | (spend["id"] < r["id"]))]
        if len(earlier):
            first = earlier.iloc[0]
            hours = int((r["date"] - first["date"]).total_seconds() // 3600)
            flags.append(Flag("duplicate_charge", 1.0, float(r["spend"]), int(r["id"]), r["merchant"], r["category"],
                              {**_row_details(r), "first_charge_date": first["date"].date().isoformat(),
                               "first_transaction_id": int(first["id"]), "hours_apart": hours}))
    return flags


def recurring_merchants(df: pd.DataFrame, month: str, s: Settings) -> list[dict[str, Any]]:
    """Merchants charged about once a month (median monthly count 1) in >= SUBSCRIPTION_MIN_MONTHS
    months up to `month` (at most twice this month, to allow a duplicate), on a similar day of the month,
    whose earlier charges are all stable or whose category is a bill (BILL_CATEGORIES), so a shop you
    happen to visit monthly does not count.

    Each entry: merchant, category, transaction_id, amount this month, earlier monthly amounts,
    and whether the earlier amounts were stable (within PRICE_HIKE_PCT of each other).
    """
    spend = df[(df["amount"] < 0) & (df["month"] <= month)]
    factor = 1 + s.price_hike_pct / 100
    out = []
    for merchant, g in spend.groupby("merchant"):
        firsts = g.sort_values(["date", "id"]).groupby("month").head(1).set_index("month")
        if month not in firsts.index or len(firsts) < s.subscription_min_months:
            continue
        per_month = g.groupby("month").size()
        if per_month.median() > 1 or per_month[month] > 2:  # frequent merchant (rides, groceries); 2 = a duplicate
            continue
        days = firsts["date"].dt.day
        if int(days.max() - days.min()) > s.subscription_day_tolerance:
            continue
        prior = firsts.loc[firsts.index < month, "spend"].astype(float).tolist()
        cur = firsts.loc[month]
        every_prior = g.loc[g["month"] < month, "spend"].astype(float)  # all earlier charges, not just firsts
        stable = bool(prior) and every_prior.max() <= every_prior.min() * factor
        if not stable and cur["category"] not in BILL_CATEGORIES:
            continue  # a varying amount is only a bill in bill-like categories (rent, utilities, ...)
        out.append({
            "merchant": merchant, "category": cur["category"], "transaction_id": int(cur["id"]),
            "amount": round(float(cur["spend"]), 2), "previous_amounts": [round(x, 2) for x in prior],
            "stable": stable, "date": cur["date"],
        })
    return out


def detect_price_hikes(df: pd.DataFrame, month: str, s: Settings) -> list[Flag]:
    """Recurring, previously stable charge that rose more than PRICE_HIKE_PCT vs last month."""
    flags = []
    for rec in recurring_merchants(df, month, s):
        prev = rec["previous_amounts"][-1] if rec["previous_amounts"] else None
        if not rec["stable"] or not prev or rec["amount"] <= prev * (1 + s.price_hike_pct / 100):
            continue
        pct = (rec["amount"] / prev - 1) * 100
        flags.append(Flag("subscription_price_hike", min(1.0, pct / (5 * s.price_hike_pct)), rec["amount"] - prev,
                          rec["transaction_id"], rec["merchant"], rec["category"],
                          {"merchant": rec["merchant"], "category": rec["category"], "date": rec["date"].date().isoformat(),
                           "amount": rec["amount"], "previous_amount": prev, "increase_pct": round(pct, 1),
                           "increase": round(rec["amount"] - prev, 2)}))
    return flags


def detect_new_merchants(df: pd.DataFrame, month: str, s: Settings) -> list[Flag]:
    """First-ever merchant above the category percentile. Skipped in the first month of data."""
    if not (df["month"] < month).any():
        return []
    spend = spend_only(df)
    flags = []
    for _, r in spend[spend["month"] == month].iterrows():
        if ((df["merchant"] == r["merchant"]) & (df["date"] < r["date"])).any():
            continue
        if ((df["merchant"] == r["merchant"]) & (df["date"] == r["date"]) & (df["id"] < r["id"])).any():
            continue
        hist = _trailing(spend, r["category"], r["date"], s.anomaly_lookback_days)
        if len(hist) < s.anomaly_min_history:
            continue
        p = float(np.percentile(hist, s.new_merchant_percentile))
        if r["spend"] > p:
            ratio = float(r["spend"]) / p
            flags.append(Flag("new_merchant_large", min(1.0, ratio / 2), float(r["spend"]), int(r["id"]),
                              r["merchant"], r["category"],
                              {**_row_details(r), "category_percentile": s.new_merchant_percentile,
                               "category_percentile_amount": round(p, 2), "times_percentile": round(ratio, 2)}))
    return flags


def detect_surges(df: pd.DataFrame, month: str, s: Settings) -> list[Flag]:
    """Category month total > SURGE_RATIO x average of up to SURGE_LOOKBACK_MONTHS earlier months."""
    spend = spend_only(df)
    prior_months = sorted(m for m in df["month"].unique() if m < month)[-s.surge_lookback_months:]
    if not prior_months:
        return []
    totals = spend.groupby(["category", "month"])["spend"].sum()
    flags = []
    for cat in sorted(spend["category"].unique()):
        total = float(totals.get((cat, month), 0.0))
        avg = float(np.mean([totals.get((cat, m), 0.0) for m in prior_months]))
        if avg > 0 and total > s.surge_ratio * avg:
            ratio = total / avg
            flags.append(Flag("category_surge", min(1.0, (ratio - 1) / (2 * (s.surge_ratio - 1))), total - avg,
                              None, None, cat,
                              {"category": cat, "month_total": round(total, 2), "trailing_average": round(avg, 2),
                               "ratio": round(ratio, 2), "months_averaged": len(prior_months),
                               "increase": round(total - avg, 2)}))
    return flags


DETECTORS = (detect_amount_outliers, detect_duplicates, detect_price_hikes, detect_new_merchants, detect_surges)


# --------------------------------------------------------------------------- severity, allow-list, storage


def severity(flag: Flag, month_amounts: np.ndarray, s: Settings) -> tuple[Severity, float]:
    """Normalised score x amount weight, bucketed by the configured cutoffs."""
    rank = float((month_amounts <= flag.amount).mean()) if len(month_amounts) else 1.0
    score = round(flag.norm * (0.5 + 0.5 * rank), 3)
    if score >= s.severity_high_cutoff:
        return Severity.high, score
    if score >= s.severity_medium_cutoff:
        return Severity.medium, score
    return Severity.low, score


def is_allowed(flag: Flag, allow: list[AllowList], month: str) -> bool:
    """True if the merchant was dismissed as expected, or, for surges, the category in this month."""
    for a in allow:
        if a.anomaly_type not in (None, flag.type):
            continue
        if a.month not in (None, month):
            continue
        if flag.type == "category_surge" and a.category and a.category == flag.category:
            return True
        if flag.merchant and a.merchant_clean == flag.merchant:
            return True
    return False


def detect(df: pd.DataFrame, month: str, s: Settings) -> list[Flag]:
    """Run every detector for one month (no allow-list, no storage)."""
    return [f for det in DETECTORS for f in det(df, month, s)]


def run_detectors(session: Session, user_id: int, month: str, s: Settings | None = None) -> list[Anomaly]:
    """Detect, score and store the user's anomalies for `month`, replacing earlier undismissed ones."""
    s = s or get_settings()
    df = load_frame(session, user_id)
    allow = list(session.exec(select(AllowList).where(AllowList.user_id == user_id)).all())
    flags = [f for f in detect(df, month, s) if not is_allowed(f, allow, month)]
    month_amounts = spend_only(df).loc[lambda d: d["month"] == month, "spend"].to_numpy(dtype=float)

    existing = session.exec(select(Anomaly).where(Anomaly.user_id == user_id, Anomaly.month == month)).all()
    dismissed = {(a.type, a.transaction_id, a.details_json) for a in existing if a.dismissed}
    # keep explanations of flags that come back unchanged, so a re-run costs no LLM calls
    explained = {(a.type, a.transaction_id, a.details_json): (a.explanation, a.model)
                 for a in existing if not a.dismissed and a.explanation}
    session.exec(delete(Anomaly).where(Anomaly.user_id == user_id, Anomaly.month == month,  # type: ignore[call-overload]
                                       col(Anomaly.dismissed).is_(False)))
    stored = []
    for f in flags:
        sev, score = severity(f, month_amounts, s)
        details = json.dumps(f.details, sort_keys=True)
        key = (f.type, f.transaction_id, details)
        if key in dismissed:
            continue
        explanation, model = explained.get(key, (None, None))
        a = Anomaly(user_id=user_id, transaction_id=f.transaction_id, month=month, type=f.type, severity=sev, score=score,
                    details_json=details, explanation=explanation, model=model)
        session.add(a)
        stored.append(a)
    session.commit()
    for a in stored:
        session.refresh(a)
    return stored


def dismiss(session: Session, anomaly: Anomaly, allow: bool = True) -> AllowList | None:
    """Mark as expected and, by default, allow-list it for this detector.

    Merchants are allow-listed permanently; a category surge only for its own month.
    """
    anomaly.dismissed = True
    session.add(anomaly)
    entry = None
    if allow:
        details = json.loads(anomaly.details_json)
        if anomaly.type == "category_surge":
            entry = AllowList(user_id=anomaly.user_id, category=details.get("category"), anomaly_type=anomaly.type,
                              month=anomaly.month, anomaly_id=anomaly.id)
        else:
            entry = AllowList(user_id=anomaly.user_id, merchant_clean=details.get("merchant"),
                              anomaly_type=anomaly.type, anomaly_id=anomaly.id)
        session.add(entry)
    session.commit()
    return entry


def undismiss(session: Session, anomaly: Anomaly) -> int:
    """Reverse a dismissal: un-hide the anomaly and remove the allow-list entries it created."""
    anomaly.dismissed = False
    session.add(anomaly)
    entries = session.exec(select(AllowList).where(AllowList.anomaly_id == anomaly.id)).all()
    for e in entries:
        session.delete(e)
    session.commit()
    return len(entries)


def remove_allow(session: Session, entry: AllowList) -> None:
    """Delete an allow-list entry and un-dismiss the anomaly that created it, if any."""
    if entry.anomaly_id is not None:
        a = session.get(Anomaly, entry.anomaly_id)
        if a is not None:
            a.dismissed = False
            session.add(a)
    session.delete(entry)
    session.commit()


def month_of(d: date) -> str:
    """YYYY-MM for a date."""
    return f"{d.year:04d}-{d.month:02d}"
