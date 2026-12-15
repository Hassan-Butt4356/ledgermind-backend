"""SQLModel engine, session dependency and database initialisation."""

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, event, inspect, text
from sqlalchemy.engine import make_url
from sqlmodel import Session, SQLModel, create_engine, select

from app import models  # noqa: F401  (registers tables on SQLModel.metadata)
from app.config import get_settings
from app.taxonomy import CATEGORIES, DEFAULT_RULES, INCOME_CATEGORIES


def _ensure_sqlite_dir(url: str) -> None:
    """Create the parent folder of a file-based SQLite database."""
    parsed = make_url(url)
    if parsed.get_backend_name() == "sqlite" and parsed.database not in (None, "", ":memory:"):
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_engine() -> Engine:
    """Build the engine from `DATABASE_URL` once (clear the cache in tests)."""
    url = get_settings().database_url
    _ensure_sqlite_dir(url)
    is_sqlite = url.startswith("sqlite")
    engine = create_engine(url, connect_args={"check_same_thread": False} if is_sqlite else {})
    if is_sqlite:
        event.listen(engine, "connect", _sqlite_pragmas)
    return engine


def _sqlite_pragmas(dbapi_conn, _record) -> None:  # noqa: ANN001
    """SQLite leaves foreign keys off unless asked, per connection."""
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA foreign_keys=ON")
    cur.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency yielding a session."""
    with Session(get_engine()) as session:
        yield session


def seed_categories(session: Session) -> int:
    """Insert any missing taxonomy categories; return how many were added."""
    existing = set(session.exec(select(models.Category.name)).all())
    missing = [name for name in CATEGORIES if name not in existing]
    for name in missing:
        session.add(models.Category(name=name, is_income=name in INCOME_CATEGORIES))
    session.commit()
    return len(missing)


def seed_rules(session: Session) -> int:
    """Insert the default system rules once (only when the rules table is empty)."""
    if session.exec(select(models.Rule)).first() is not None:
        return 0
    for pattern, category, priority in DEFAULT_RULES:
        session.add(models.Rule(pattern=pattern, category=category, priority=priority))
    session.commit()
    return len(DEFAULT_RULES)


def fail_interrupted_jobs(session: Session) -> int:
    """Mark jobs left queued/running by a previous process as failed (they cannot resume)."""
    stuck = (models.JobStatus.queued, models.JobStatus.running)
    n = 0
    for table in (models.ImportJob, models.Insight):
        for row in session.exec(select(table).where(table.status.in_(stuck))).all():  # type: ignore[attr-defined]
            row.status, row.error = models.JobStatus.failed, "interrupted by a server restart; start it again"
            session.add(row)
            n += 1
    session.commit()
    return n


def add_missing_columns(engine: Engine) -> list[str]:
    """Additive schema upgrade: add nullable columns that newer versions define but an older
    database lacks (SQLite ALTER TABLE ADD COLUMN). Never drops or changes anything."""
    added = []
    insp = inspect(engine)
    with engine.begin() as conn:
        for table in SQLModel.metadata.sorted_tables:
            if not insp.has_table(table.name):
                continue
            have = {c["name"] for c in insp.get_columns(table.name)}
            for column in table.columns:
                if column.name in have or not column.nullable:
                    continue
                ddl = column.type.compile(dialect=engine.dialect)
                conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {ddl}'))
                added.append(f"{table.name}.{column.name}")
    return added


def init_db() -> None:
    """Create all tables, add new nullable columns, seed the taxonomy and default rules (idempotent)."""
    engine = get_engine()
    insp = inspect(engine)
    if insp.has_table("transactions") and "user_id" not in {c["name"] for c in insp.get_columns("transactions")}:
        raise RuntimeError(
            f"{make_url(get_settings().database_url).database} was created before user accounts existed and cannot "
            "be upgraded in place. Move it aside (or delete it), restart, register, and import your CSVs again.")
    SQLModel.metadata.create_all(engine)
    add_missing_columns(engine)
    with Session(engine) as session:
        seed_categories(session)
        seed_rules(session)
