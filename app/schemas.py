"""Request/response models (and, later, LLM output models)."""

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Credentials(BaseModel):
    """Email and password, for register and login."""

    email: str = Field(max_length=254)
    password: str = Field(max_length=256)


class PasswordChange(BaseModel):
    """Change the password of the logged-in account."""

    current_password: str = Field(max_length=256)
    new_password: str = Field(max_length=256)


class ResetRequest(BaseModel):
    """Ask for a password reset link by email."""

    email: str = Field(max_length=254)


class ResetConfirm(BaseModel):
    """Set a new password with the token from the reset link."""

    token: str = Field(max_length=128)
    new_password: str = Field(max_length=256)


class UserOut(BaseModel):
    """An account, without secrets."""

    id: int
    email: str
    created_at: datetime
    is_admin: bool = False


class TokenOut(BaseModel):
    """A login: send `Authorization: Bearer <access_token>` on every other request."""

    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    user: UserOut


class ProviderHealth(BaseModel):
    """Reachability of the model provider and which configured models are missing."""

    provider: str
    base_url: str | None
    reachable: bool
    required_models: list[str]
    missing_models: list[str]
    error: str | None = None


class DBHealth(BaseModel):
    """Whether a trivial query against the database succeeded."""

    ok: bool
    error: str | None = None


class HealthResponse(BaseModel):
    """Body of GET /health."""

    status: Literal["ok", "error"]
    app: Literal["ok"] = "ok"
    db: DBHealth
    llm: ProviderHealth
    message: str


# --------------------------------------------------------------------------- imports


class ColumnMapping(BaseModel):
    """Which CSV columns hold which field. Give `amount` (signed) or `debit`/`credit`."""

    date: str
    description: str
    amount: str | None = None
    debit: str | None = None
    credit: str | None = None
    currency: str | None = None
    date_format: str | None = None  # strftime format; None = let pandas infer
    dayfirst: bool | None = None  # None = detect from the data; ambiguous dates are an error
    negate_amount: bool = False  # set when the bank shows spending as positive amounts

    @model_validator(mode="after")
    def _amount_columns(self) -> "ColumnMapping":
        if not self.amount and not (self.debit or self.credit):
            raise ValueError("map either `amount` or `debit`/`credit`")
        if self.amount and (self.debit or self.credit):
            raise ValueError("map `amount` or `debit`/`credit`, not both")
        return self


class ImportPreview(BaseModel):
    """Columns found in an uploaded CSV, a guessed mapping and the first rows."""

    columns: list[str]
    mapping: ColumnMapping | None
    sample: list[dict[str, str]]


class ImportJobOut(BaseModel):
    """Status of a background import, for polling."""

    id: int
    filename: str
    rows: int
    inserted: int
    duplicates: int
    status: str
    progress: float
    error: str | None


# --------------------------------------------------------------------------- categorization


class CategorizedItem(BaseModel):
    """One LLM categorization; confidence is clamped into [0, 1].

    All fields are required: with schema-constrained decoding a field that has a
    default is optional, and small models then skip it.
    """

    id: int
    category: str
    merchant_clean: str
    confidence: float
    reason: str

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp(cls, v: object) -> float:
        return min(max(float(v), 0.0), 1.0)  # type: ignore[arg-type]


class CategorizationBatch(BaseModel):
    """LLM output for one batch of transactions."""

    items: list[CategorizedItem]


class TransactionOut(BaseModel):
    """A transaction as returned by the API."""

    id: int
    date: date
    raw_description: str
    merchant_clean: str
    amount: float
    currency: str
    category: str | None
    confidence: float | None
    source: str | None
    needs_review: bool
    model: str | None
    import_id: int | None


class TransactionPatch(BaseModel):
    """Body of PATCH /transactions/{id}."""

    category: str


class CorrectionResult(BaseModel):
    """Result of a category correction."""

    transaction: TransactionOut
    vector_updated: bool  # False if the Chroma upsert failed; re-run scripts/seed_vectors.py


class RuleIn(BaseModel):
    """Body of POST /rules."""

    pattern: str
    category: str
    priority: int = 0


class RuleOut(RuleIn):
    """A stored rule."""

    id: int


# --------------------------------------------------------------------------- anomalies


class AnomalyOut(BaseModel):
    """A stored anomaly with its evidence."""

    id: int
    transaction_id: int | None
    month: str
    type: str
    severity: str
    score: float
    details: dict[str, Any]
    dismissed: bool
    explanation: str | None
    model: str | None
    rule_text: str = ""  # what the detector found, in plain words (no LLM)


class AllowListOut(BaseModel):
    """An allow-list entry."""

    id: int
    merchant_clean: str | None
    category: str | None
    anomaly_type: str | None
    month: str | None
    anomaly_id: int | None
    created_at: datetime


class AnomalyPatch(BaseModel):
    """Body of PATCH /anomalies/{id}: dismiss as expected (allow-lists the merchant by default)."""

    dismissed: bool = True
    allow: bool = True


# --------------------------------------------------------------------------- insights and stats


class InsightOut(BaseModel):
    """A monthly report with the facts behind it."""

    month: str
    status: str
    narrative: str
    validated: bool
    rejected_for: str | None = None  # why the model's drafts failed, when the template is shown
    model: str | None
    facts: dict[str, Any]
    error: str | None
    created_at: datetime


# --------------------------------------------------------------------------- admin: LLM usage


class CallStats(BaseModel):
    """Calls grouped by model or purpose (or all of them, for the totals)."""

    key: str
    calls: int
    ok: int
    invalid: int  # the model answered, but not in the expected shape
    errors: int  # timeouts, connection errors, provider errors
    avg_ms: int | None
    p95_ms: int | None
    prompt_tokens: int
    output_tokens: int
    tokens_per_s: float | None  # output tokens per second of generation, where the provider reports them
    items: int  # texts embedded (embeddings) or calls (chat)


class DayStats(BaseModel):
    """Calls on one day (UTC)."""

    date: str
    calls: int
    failed: int
    output_tokens: int


class FailedCall(BaseModel):
    """A recent call that did not return a usable answer."""

    created_at: datetime
    purpose: str
    model: str
    status: str
    error: str | None
    latency_ms: int


class CategorizationQuality(BaseModel):
    """How transactions created in the window got their category."""

    total: int
    by_source: dict[str, int]  # rule | rag | llm | user
    needs_review: int
    llm_avg_confidence: float | None
    by_model: dict[str, int]  # model that produced the category (LLM and RAG rows)


class ReportQuality(BaseModel):
    """Reports and anomaly explanations written in the window."""

    done: int
    validated: int  # the model's text passed the number validator
    template: int  # fell back to the template after the retry
    failed: int
    explanations_ai: int
    explanations_template: int


class UserUsage(BaseModel):
    """One account's activity in the window."""

    email: str
    transactions: int
    llm_rows: int
    reports: int


class LlmOverview(BaseModel):
    """Everything on the admin LLM usage page."""

    days: int
    since: datetime
    provider: str
    models: dict[str, str]  # role -> configured model name
    totals: CallStats
    by_model: list[CallStats]
    by_purpose: list[CallStats]
    daily: list[DayStats]
    recent_failures: list[FailedCall]
    categorization: CategorizationQuality
    reports: ReportQuality
    users: list[UserUsage]
    user_count: int


# --------------------------------------------------------------------------- notifications


class NotificationOut(BaseModel):
    """One entry of the bell menu."""

    id: int
    kind: str
    title: str
    body: str
    link: str | None
    read: bool
    created_at: datetime


class NotificationList(BaseModel):
    """The newest notifications and the unread count for the badge."""

    unread: int
    items: list[NotificationOut]
