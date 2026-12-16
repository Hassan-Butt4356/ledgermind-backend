"""LLM usage for the admin page: call statistics from `llm_calls` plus the quality signals
already stored with each categorization, report and anomaly explanation. All users."""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime, timedelta

from sqlmodel import Session, col, func, select

from app.config import Settings
from app.models import Anomaly, Insight, JobStatus, LlmCall, Source, Transaction, User, utcnow
from app.schemas import (CallStats, CategorizationQuality, DayStats, FailedCall, LlmOverview, ReportQuality,
                         UserUsage)


def percentile(values: list[int], q: float) -> int | None:
    """Nearest-rank percentile (q in 0..1) of `values`, or None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def call_stats(key: str, calls: Iterable[LlmCall]) -> CallStats:
    """Counts, latency and tokens for a group of calls."""
    rows = list(calls)
    latencies = [c.latency_ms for c in rows]
    with_tokens = [c for c in rows if c.output_tokens]
    gen_seconds = sum(c.latency_ms for c in with_tokens) / 1000
    output = sum(c.output_tokens or 0 for c in rows)
    return CallStats(
        key=key,
        calls=len(rows),
        ok=sum(c.status == "ok" for c in rows),
        invalid=sum(c.status == "invalid" for c in rows),
        errors=sum(c.status == "error" for c in rows),
        avg_ms=round(sum(latencies) / len(latencies)) if latencies else None,
        p95_ms=percentile(latencies, 0.95),
        prompt_tokens=sum(c.prompt_tokens or 0 for c in rows),
        output_tokens=output,
        tokens_per_s=round(sum(c.output_tokens or 0 for c in with_tokens) / gen_seconds, 1) if gen_seconds else None,
        items=sum(c.items for c in rows),
    )


def grouped(calls: list[LlmCall], attr: str) -> list[CallStats]:
    """call_stats per value of `attr` (model or purpose), busiest first."""
    groups: dict[str, list[LlmCall]] = defaultdict(list)
    for c in calls:
        groups[getattr(c, attr)].append(c)
    return sorted((call_stats(k, v) for k, v in groups.items()), key=lambda s: -s.calls)


def daily(calls: list[LlmCall], since: datetime, now: datetime) -> list[DayStats]:
    """One entry per UTC day from `since` to `now`, including days without calls."""
    by_day: dict[str, list[LlmCall]] = defaultdict(list)
    for c in calls:
        by_day[c.created_at.date().isoformat()].append(c)
    days, day = [], since.date()
    while day <= now.date():
        rows = by_day.get(day.isoformat(), [])
        days.append(DayStats(date=day.isoformat(), calls=len(rows), failed=sum(c.status != "ok" for c in rows),
                             output_tokens=sum(c.output_tokens or 0 for c in rows)))
        day += timedelta(days=1)
    return days


def categorization(session: Session, since: datetime) -> CategorizationQuality:
    """How the window's transactions were categorized."""
    rows = session.exec(select(Transaction.source, Transaction.model, Transaction.confidence, Transaction.needs_review)
                        .where(Transaction.created_at >= since)).all()
    llm_conf = [conf for src, _, conf, _ in rows if src == Source.llm and conf is not None]
    return CategorizationQuality(
        total=len(rows),
        by_source=dict(Counter((src.value if src else "none") for src, _, _, _ in rows)),
        needs_review=sum(bool(review) for *_, review in rows),
        llm_avg_confidence=round(sum(llm_conf) / len(llm_conf), 3) if llm_conf else None,
        by_model=dict(Counter(model for _, model, _, _ in rows if model)),
    )


def report_quality(session: Session, since: datetime) -> ReportQuality:
    """Outcome of the window's reports and anomaly explanations."""
    reports = session.exec(select(Insight.status, Insight.validated).where(Insight.created_at >= since)).all()
    done = [validated for status, validated in reports if status == JobStatus.done]
    explained = session.exec(select(Anomaly.model).where(Anomaly.created_at >= since,
                                                         col(Anomaly.explanation).is_not(None))).all()
    return ReportQuality(
        done=len(done), validated=sum(done), template=len(done) - sum(done),
        failed=sum(status == JobStatus.failed for status, _ in reports),
        explanations_ai=sum(m is not None for m in explained),
        explanations_template=sum(m is None for m in explained),
    )


def user_usage(session: Session, since: datetime, limit: int = 20) -> list[UserUsage]:
    """The most active accounts in the window by transactions categorized."""
    tx = dict(session.exec(select(Transaction.user_id, func.count()).where(Transaction.created_at >= since)
                           .group_by(Transaction.user_id)).all())
    llm_rows = dict(session.exec(select(Transaction.user_id, func.count())
                                 .where(Transaction.created_at >= since, Transaction.source == Source.llm)
                                 .group_by(Transaction.user_id)).all())
    reports = dict(session.exec(select(Insight.user_id, func.count()).where(Insight.created_at >= since)
                                .group_by(Insight.user_id)).all())
    active = set(tx) | set(reports)
    users = session.exec(select(User).where(col(User.id).in_(active))).all() if active else []
    out = [UserUsage(email=u.email, transactions=tx.get(u.id, 0), llm_rows=llm_rows.get(u.id, 0),
                     reports=reports.get(u.id, 0)) for u in users]
    return sorted(out, key=lambda u: (-u.transactions, -u.reports, u.email))[:limit]


def overview(session: Session, s: Settings, days: int) -> LlmOverview:
    """The admin page's data for the last `days` days."""
    now = utcnow()
    since = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
    calls = list(session.exec(select(LlmCall).where(LlmCall.created_at >= since)).all())
    failures = sorted((c for c in calls if c.status != "ok"), key=lambda c: c.created_at, reverse=True)[:10]
    return LlmOverview(
        days=days,
        since=since,
        provider=s.llm_provider,
        models={"categorize": s.llm_model, "reports": s.insights_model, "embeddings": s.embed_model},
        totals=call_stats("all", calls),
        by_model=grouped(calls, "model"),
        by_purpose=grouped(calls, "purpose"),
        daily=daily(calls, since, now),
        recent_failures=[FailedCall.model_validate(c, from_attributes=True) for c in failures],
        categorization=categorization(session, since),
        reports=report_quality(session, since),
        users=user_usage(session, since),
        user_count=session.exec(select(func.count()).select_from(User)).one(),
    )
