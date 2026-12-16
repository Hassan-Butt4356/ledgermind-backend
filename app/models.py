"""SQLModel tables.

The seven tables from the spec, plus `allowlist` (for "dismiss as expected") and
`users` / `auth_tokens` for accounts. Every user-owned row carries `user_id`.
Amounts are signed: negative = money out, positive = money in.
"""

from datetime import date as date_type
from datetime import datetime, timezone
from enum import Enum

from sqlalchemy import UniqueConstraint
from sqlmodel import Field, SQLModel


def utcnow() -> datetime:
    """Timezone-aware current UTC time (default for created_at columns)."""
    return datetime.now(timezone.utc)


class Source(str, Enum):
    """Which cascade stage produced a transaction's category."""

    rule = "rule"
    rag = "rag"
    llm = "llm"
    user = "user"


class JobStatus(str, Enum):
    """Lifecycle of a background import job."""

    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class Severity(str, Enum):
    """Anomaly severity bucket."""

    low = "low"
    medium = "medium"
    high = "high"


class User(SQLModel, table=True):
    """An account. Passwords are stored only as scrypt hashes."""

    __tablename__ = "users"

    id: int | None = Field(default=None, primary_key=True)
    email: str = Field(unique=True, index=True)  # stored lower-case
    password_hash: str
    created_at: datetime = Field(default_factory=utcnow)


class PasswordReset(SQLModel, table=True):
    """A one-time password reset link. Only the SHA-256 of the token is stored."""

    __tablename__ = "password_resets"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True, ondelete="CASCADE")
    token_hash: str = Field(unique=True, index=True)
    expires_at: datetime
    created_at: datetime = Field(default_factory=utcnow)


class AuthToken(SQLModel, table=True):
    """A login session. Only the SHA-256 of the bearer token is stored."""

    __tablename__ = "auth_tokens"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True, ondelete="CASCADE")
    token_hash: str = Field(unique=True, index=True)
    expires_at: datetime
    created_at: datetime = Field(default_factory=utcnow)


class Category(SQLModel, table=True):
    """Fixed taxonomy of about 15 categories."""

    __tablename__ = "categories"

    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(unique=True, index=True)
    parent: str | None = None
    is_income: bool = False


class Rule(SQLModel, table=True):
    """Regex rule matched against `merchant_clean`; highest priority wins."""

    __tablename__ = "rules"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int | None = Field(default=None, foreign_key="users.id", index=True)  # None = built-in, for everyone
    pattern: str
    category: str = Field(foreign_key="categories.name")
    priority: int = 0
    created_at: datetime = Field(default_factory=utcnow)


class ImportJob(SQLModel, table=True):
    """Tracks one CSV upload and its background categorization."""

    __tablename__ = "import_jobs"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    filename: str
    rows: int = 0  # rows in the file
    inserted: int = 0  # new transactions stored
    duplicates: int = 0  # rows skipped because their hash already existed
    status: JobStatus = JobStatus.queued
    progress: float = 0.0  # 0.0 .. 1.0
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class Transaction(SQLModel, table=True):
    """One bank transaction with its category and how it was decided."""

    __tablename__ = "transactions"
    __table_args__ = (UniqueConstraint("user_id", "hash"),)  # two users may import the same statement

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    date: date_type = Field(index=True)
    raw_description: str
    merchant_clean: str = Field(index=True)
    amount: float
    currency: str
    category: str | None = Field(default=None, index=True, foreign_key="categories.name")
    confidence: float | None = None
    source: Source | None = None
    needs_review: bool = Field(default=False, index=True)
    model: str | None = None  # model that produced the category (rule 7)
    import_id: int | None = Field(default=None, foreign_key="import_jobs.id", index=True)
    hash: str = Field(index=True)
    created_at: datetime = Field(default_factory=utcnow)


class Correction(SQLModel, table=True):
    """Audit trail of user category fixes; each is also upserted into Chroma."""

    __tablename__ = "corrections"

    id: int | None = Field(default=None, primary_key=True)
    transaction_id: int = Field(foreign_key="transactions.id", index=True)
    old_category: str | None = None
    new_category: str
    created_at: datetime = Field(default_factory=utcnow)


class Anomaly(SQLModel, table=True):
    """Output of a deterministic detector. Category surges have no transaction."""

    __tablename__ = "anomalies"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    transaction_id: int | None = Field(default=None, foreign_key="transactions.id", index=True)
    month: str = Field(index=True)  # YYYY-MM
    type: str = Field(index=True)
    severity: Severity
    score: float
    details_json: str = "{}"
    dismissed: bool = False
    explanation: str | None = None  # one-line LLM explanation
    model: str | None = None  # model that wrote the explanation
    created_at: datetime = Field(default_factory=utcnow)


class Insight(SQLModel, table=True):
    """Monthly report: the facts and the narrative are stored together."""

    __tablename__ = "insights"
    __table_args__ = (UniqueConstraint("user_id", "month"),)

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    month: str = Field(index=True)  # report key: YYYY-MM, or several joined by commas
    facts_json: str
    narrative: str
    validated: bool = False  # True only when an LLM narrative passed the number validator
    rejected_for: str | None = None  # why the model's last draft failed, when the template is shown
    model: str | None = None  # None when the template fallback wrote it
    status: JobStatus = JobStatus.queued
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class AllowList(SQLModel, table=True):
    """Merchants (or, for surges, categories) dismissed as expected; detectors skip them."""

    __tablename__ = "allowlist"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    merchant_clean: str | None = Field(default=None, index=True)
    category: str | None = None
    anomaly_type: str | None = None  # None = allow for every detector
    month: str | None = None  # set for category surges: the dismissal covers that month only
    anomaly_id: int | None = Field(default=None, foreign_key="anomalies.id", ondelete="SET NULL")
    created_at: datetime = Field(default_factory=utcnow)


class LlmCall(SQLModel, table=True):
    """One request to the model provider, for the admin usage page. No prompt or answer text is kept."""

    __tablename__ = "llm_calls"

    id: int | None = Field(default=None, primary_key=True)
    purpose: str = Field(index=True)  # categorize | explain | report | embed | other
    model: str = Field(index=True)
    status: str = Field(index=True)  # ok | invalid (unparseable answer) | error (timeout, connection, ...)
    error: str | None = None
    latency_ms: int
    items: int = 1  # texts embedded in one batch; 1 for chat calls
    prompt_tokens: int | None = None  # as reported by the provider, when it reports them
    output_tokens: int | None = None
    created_at: datetime = Field(default_factory=utcnow, index=True)


class Notification(SQLModel, table=True):
    """A message for the bell menu, written when a background job (report, import) finishes."""

    __tablename__ = "notifications"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    kind: str  # report_ready | report_failed | import_done | import_failed
    title: str
    body: str = ""
    link: str | None = None  # app path to open on click
    read: bool = False
    created_at: datetime = Field(default_factory=utcnow, index=True)
