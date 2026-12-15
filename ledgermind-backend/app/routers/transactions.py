"""Transactions, review queue, corrections, recategorization, rules and categories."""

import re

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlmodel import Session, col, func, select

from app.db import get_engine, get_session
from app.routers.auth import get_owned, uid
from app.models import Category, ImportJob, JobStatus, Rule, Transaction
from app.schemas import CorrectionResult, RuleIn, RuleOut, TransactionOut, TransactionPatch
from app.services import categorizer
from app.taxonomy import CATEGORIES

router = APIRouter(tags=["transactions"])


def month_bounds(month: str) -> tuple[str, str]:
    """'2026-11' -> ('2026-11-01', '2026-12-01'); 422 on a bad month."""
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
        raise HTTPException(422, "month must be YYYY-MM")
    y, m = int(month[:4]), int(month[5:])
    nxt = f"{y + 1}-01" if m == 12 else f"{y}-{m + 1:02d}"
    return f"{month}-01", f"{nxt}-01"


def filtered(user_id: int, month: str | None, category: str | None, needs_review: bool | None):  # noqa: ANN201
    """Select statement for the user's transactions with these filters."""
    stmt = select(Transaction).where(Transaction.user_id == user_id)
    if month:
        lo, hi = month_bounds(month)
        stmt = stmt.where(col(Transaction.date) >= lo, col(Transaction.date) < hi)
    if category:
        stmt = stmt.where(Transaction.category == category)
    if needs_review is not None:
        stmt = stmt.where(Transaction.needs_review == needs_review)
    return stmt


@router.get("/transactions", response_model=list[TransactionOut])
def list_transactions(
    month: str | None = Query(None, description="YYYY-MM"),
    category: str | None = None,
    needs_review: bool | None = None,
    limit: int = Query(500, le=5000),
    offset: int = 0,
    session: Session = Depends(get_session),
    user_id: int = Depends(uid),
) -> list[Transaction]:
    """Filter by month, category and review status; newest first."""
    stmt = filtered(user_id, month, category, needs_review).order_by(col(Transaction.date).desc(), col(Transaction.id).desc())
    return list(session.exec(stmt.offset(offset).limit(limit)).all())


@router.patch("/transactions/{txn_id}", response_model=CorrectionResult)
def correct_transaction(txn_id: int, body: TransactionPatch, session: Session = Depends(get_session),
                        user_id: int = Depends(uid)) -> CorrectionResult:
    """Change the category: writes a correction and upserts the merchant into Chroma."""
    txn = get_owned(session, Transaction, txn_id, user_id, "transaction")
    try:
        _, vector_ok = categorizer.apply_correction(session, txn, body.category)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return CorrectionResult(transaction=TransactionOut.model_validate(txn, from_attributes=True), vector_updated=vector_ok)


def _run_recategorize(job_id: int, ids: list[int]) -> None:
    with Session(get_engine()) as session:
        job = session.get(ImportJob, job_id)
        assert job is not None
        try:
            job.status = JobStatus.running
            session.add(job)
            session.commit()
            txns = list(session.exec(select(Transaction).where(col(Transaction.id).in_(ids))).all())

            def progress(done: int, total: int) -> None:
                job.progress = round(done / max(total, 1), 3)
                session.add(job)
                session.commit()

            categorizer.categorize_transactions(session, txns, progress=progress)
            job.status, job.progress = JobStatus.done, 1.0
        except Exception as exc:  # noqa: BLE001
            session.rollback()
            job.status, job.error = JobStatus.failed, f"{type(exc).__name__}: {exc}"
        session.add(job)
        session.commit()


@router.post("/transactions/recategorize", status_code=status.HTTP_202_ACCEPTED)
def recategorize(background: BackgroundTasks, session: Session = Depends(get_session),
                 user_id: int = Depends(uid)) -> dict[str, int]:
    """Re-run the cascade on rows that need review or have no category (job polled via /imports/{id})."""
    ids = list(session.exec(select(Transaction.id).where(
        Transaction.user_id == user_id,
        (col(Transaction.needs_review).is_(True)) | (col(Transaction.category).is_(None)),
    )).all())
    job = ImportJob(user_id=user_id, filename="recategorize", rows=len(ids), inserted=0)
    session.add(job)
    session.commit()
    session.refresh(job)
    assert job.id is not None
    background.add_task(_run_recategorize, job.id, [i for i in ids if i is not None])
    return {"job_id": job.id, "rows": len(ids)}


@router.get("/transactions/review-count")
def review_count(session: Session = Depends(get_session), user_id: int = Depends(uid)) -> dict[str, int]:
    """Size of the user's review queue."""
    n = session.exec(select(func.count()).select_from(Transaction).where(
        Transaction.user_id == user_id, col(Transaction.needs_review).is_(True))).one()
    return {"needs_review": int(n)}


@router.get("/rules", response_model=list[RuleOut])
def list_rules(session: Session = Depends(get_session), user_id: int = Depends(uid)) -> list[Rule]:
    """Built-in rules and the user's own, in evaluation order."""
    return categorizer.load_rules(session, user_id)


@router.post("/rules", response_model=RuleOut, status_code=status.HTTP_201_CREATED)
def add_rule(body: RuleIn, session: Session = Depends(get_session), user_id: int = Depends(uid)) -> Rule:
    """Add a regex rule (validated) for a known category; it applies to this user only."""
    try:
        re.compile(body.pattern)
    except re.error as exc:
        raise HTTPException(422, f"invalid regex: {exc}") from exc
    if body.category not in CATEGORIES:
        raise HTTPException(422, f"unknown category {body.category!r}")
    rule = Rule(user_id=user_id, pattern=body.pattern, category=body.category, priority=body.priority)
    session.add(rule)
    session.commit()
    session.refresh(rule)
    return rule


@router.get("/categories")
def list_categories(session: Session = Depends(get_session)) -> list[dict[str, object]]:
    """The fixed taxonomy."""
    return [{"name": c.name, "is_income": c.is_income} for c in session.exec(select(Category)).all()]
