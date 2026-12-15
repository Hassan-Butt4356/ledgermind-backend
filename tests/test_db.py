from datetime import date

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from app.db import get_engine, init_db
from app.models import Category, Source, Transaction
from app.taxonomy import CATEGORIES
from tests.fakes import default_user, logged_in


def test_init_db_seeds_taxonomy_idempotently() -> None:
    init_db()
    init_db()
    with Session(get_engine()) as s:
        names = s.exec(select(Category.name)).all()
        income = s.exec(select(Category).where(Category.is_income)).all()
    assert sorted(names) == sorted(CATEGORIES)
    assert len(names) == 15
    assert [c.name for c in income] == ["Income"]


def _txn(h: str) -> Transaction:
    return Transaction(user_id=default_user(), date=date(2026, 10, 1),
        raw_description="POS 4411 STARBUCKS #1234 LAHORE",
        merchant_clean="STARBUCKS",
        amount=-850.0,
        currency="PKR",
        category="Dining",
        confidence=1.0,
        source=Source.rule,
        model=None,
        hash=h,
    )


def test_transaction_round_trip_and_unique_hash() -> None:
    init_db()
    with Session(get_engine()) as s:
        s.add(_txn("abc"))
        s.commit()
        row = s.exec(select(Transaction)).one()
        assert row.source is Source.rule and row.needs_review is False
        s.add(_txn("abc"))
        with pytest.raises(IntegrityError):
            s.commit()


def test_init_db_adds_columns_missing_from_an_older_database() -> None:
    from sqlalchemy import inspect, text

    from app.db import get_engine, init_db

    engine = get_engine()
    with engine.begin() as conn:  # an allowlist table from before month/anomaly_id existed
        conn.execute(text("CREATE TABLE allowlist (id INTEGER PRIMARY KEY, merchant_clean VARCHAR, "
                          "category VARCHAR, anomaly_type VARCHAR, created_at DATETIME)"))
    init_db()
    cols = {c["name"] for c in inspect(engine).get_columns("allowlist")}
    assert {"month", "anomaly_id"} <= cols
    init_db()  # idempotent
