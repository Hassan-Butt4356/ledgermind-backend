"""CSV ingest: column mapping, amount/date parsing, merchant cleanup, dedup hashing, storage.

Everything here is deterministic. Categorization is delegated to the categorizer
from the background job (`run_import`).
"""

import hashlib
import io
import logging
import re
import tempfile
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, col, select

from app.db import get_engine
from app.models import ImportJob, JobStatus, Transaction
from app.schemas import ColumnMapping

logger = logging.getLogger("ledgermind.ingest")

# Leading tokens that carry no merchant information.
PREFIXES: frozenset[str] = frozenset(
    {"POS", "VISA", "MC", "MASTERCARD", "PAYPAL", "GOOGLE", "SQ", "DEBIT", "CARD", "PURCHASE", "ECOM"}
)
# Trailing location tokens (Pakistani cities and the abbreviations banks use).
CITIES: frozenset[str] = frozenset(
    {"LAHORE", "LHR", "KARACHI", "KHI", "ISLAMABAD", "ISB", "RAWALPINDI", "RWP", "PESHAWAR",
     "MULTAN", "FAISALABAD", "FSD", "QUETTA", "SIALKOT", "HYDERABAD", "PK", "PAK", "PAKISTAN"}
)
_STRIP_CHARS = " -_,.;:/|"
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")

ProgressFn = Callable[[int, int], None]
CategorizeFn = Callable[[Session, list[Transaction], ProgressFn], object]


@dataclass(frozen=True)
class ParsedRow:
    """One normalised CSV row before storage."""

    date: date
    raw_description: str
    amount: float
    currency: str | None


# --------------------------------------------------------------------------- merchant cleanup


def clean_merchant(raw: str) -> str:
    """Normalise a bank description to a stable merchant key.

    Uppercase; `*` becomes a space; drop tokens containing digits (card numbers, store
    ids, refs, dates) and `#` tokens; drop leading prefixes (POS, VISA, PAYPAL, ...)
    and trailing city names. `POS 4411 STARBUCKS #1234 LAHORE` -> `STARBUCKS`.
    """
    text = " ".join(raw.upper().replace("*", " ").split())
    tokens = [t for t in text.split() if not t.startswith("#") and not any(c.isdigit() for c in t)]
    while tokens and tokens[0] in PREFIXES:
        tokens.pop(0)
    while tokens and tokens[-1] in CITIES:
        tokens.pop()
    cleaned = " ".join(tokens).strip(_STRIP_CHARS)
    return cleaned or text


# --------------------------------------------------------------------------- mapping


_DATE_NAMES = ("transaction date", "txn date", "posting date", "date", "value date")
_DESC_NAMES = ("description", "narration", "details", "particulars", "memo", "payee", "merchant")
_AMOUNT_NAMES = ("amount", "transaction amount")
_DEBIT_NAMES = ("debit", "withdrawal", "withdrawals", "money out", "dr")
_CREDIT_NAMES = ("credit", "deposit", "deposits", "money in", "cr")


def _find(columns: Sequence[str], names: Sequence[str]) -> str | None:
    lowered = {c.strip().lower(): c for c in columns}
    for name in names:
        if name in lowered:
            return lowered[name]
    for name in names:
        for low, orig in lowered.items():
            if len(name) > 2 and name in low:
                return orig
    return None


def guess_mapping(columns: Sequence[str]) -> ColumnMapping | None:
    """Guess a mapping from common bank header names; None if it cannot."""
    date_col = _find(columns, _DATE_NAMES)
    desc_col = _find(columns, _DESC_NAMES)
    amount = _find(columns, _AMOUNT_NAMES)
    debit, credit = _find(columns, _DEBIT_NAMES), _find(columns, _CREDIT_NAMES)
    if not date_col or not desc_col or not (amount or debit or credit):
        return None
    currency = _find(columns, ("currency", "ccy"))
    if debit or credit:
        return ColumnMapping(date=date_col, description=desc_col, debit=debit, credit=credit, currency=currency)
    return ColumnMapping(date=date_col, description=desc_col, amount=amount, currency=currency)


# --------------------------------------------------------------------------- uploads


def check_size(content: bytes, max_mb: float) -> None:
    """Reject uploads larger than MAX_UPLOAD_MB."""
    if len(content) > max_mb * 1024 * 1024:
        raise ValueError(f"file is {len(content) / 1024 / 1024:.1f} MB; the limit is {max_mb:g} MB (MAX_UPLOAD_MB)")


def _upload_dir() -> Path:
    d = Path(tempfile.gettempdir()) / "ledgermind_uploads"
    d.mkdir(exist_ok=True)
    return d


def stash_upload(content: bytes) -> str:
    """Keep an uploaded CSV server-side between preview and import; returns an opaque token."""
    token = uuid.uuid4().hex
    (_upload_dir() / f"{token}.csv").write_bytes(content)
    return token


def _upload_path(token: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("invalid upload token")
    return _upload_dir() / f"{token}.csv"


def peek_upload(token: str) -> bytes:
    """Read a stashed upload. Raises ValueError for an unknown or expired token."""
    path = _upload_path(token)
    if not path.exists():
        raise ValueError("upload expired; choose the file again")
    return path.read_bytes()


def drop_upload(token: str) -> None:
    """Delete a stashed upload once its import has started."""
    _upload_path(token).unlink(missing_ok=True)


# --------------------------------------------------------------------------- parsing


def read_csv(content: bytes) -> pd.DataFrame:
    """Read CSV bytes as strings (no type guessing), tolerating a UTF-8 BOM."""
    return pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False, encoding="utf-8-sig")


def parse_amount(value: str) -> float:
    """Parse '1,234.50', '(1,234.50)', 'Rs. 500', '500 DR', '500-' into a float (0.0 if empty)."""
    s = value.strip().upper()
    if not s:
        return 0.0
    negative = s.startswith("(") and s.endswith(")") or s.endswith("DR") or s.endswith("-") or s.startswith("-")
    match = _NUMBER.search(s)
    if not match:
        raise ValueError(f"not an amount: {value!r}")
    number = float(match.group().replace(",", ""))
    return -number if negative else number


_NUMERIC_DATE = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})\s*$")


def detect_dayfirst(values: Sequence[str]) -> bool | None:
    """Infer the order of numeric dates like 05/11/2026.

    True = day first, False = month first, None = cannot tell (every value fits both).
    Dates that do not look like d/m/y (for example ISO 2026-11-05) are ignored.
    """
    firsts, seconds = [], []
    for v in values:
        m = _NUMERIC_DATE.match(str(v))
        if m:
            firsts.append(int(m.group(1)))
            seconds.append(int(m.group(2)))
    if not firsts:
        return False  # not d/m/y style: the order does not matter
    if any(x > 12 for x in firsts):
        return True
    if any(x > 12 for x in seconds):
        return False
    return None


def _parse_dates(series: pd.Series, mapping: ColumnMapping) -> pd.Series:
    if mapping.date_format:
        try:
            return pd.to_datetime(series, format=mapping.date_format)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"could not parse dates in column {mapping.date!r}: {exc}") from exc
    dayfirst = mapping.dayfirst
    if dayfirst is None:
        dayfirst = detect_dayfirst(series.tolist())
        if dayfirst is None:
            raise ValueError(
                f"dates in column {mapping.date!r} are ambiguous (e.g. {series.iloc[0]!r} could be day/month "
                "or month/day); set dayfirst or date_format")
    try:
        return pd.to_datetime(series, dayfirst=dayfirst, format="mixed")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"could not parse dates in column {mapping.date!r}: {exc}") from exc


def _signed_amount(row: pd.Series, mapping: ColumnMapping) -> float:
    if mapping.amount:
        value = parse_amount(row[mapping.amount])
        return -value if mapping.negate_amount else value
    debit = abs(parse_amount(row[mapping.debit])) if mapping.debit else 0.0
    credit = abs(parse_amount(row[mapping.credit])) if mapping.credit else 0.0
    return credit - debit


def parse_rows(df: pd.DataFrame, mapping: ColumnMapping) -> list[ParsedRow]:
    """Apply the mapping; skip blank-description and zero-amount rows.

    Raises ValueError naming missing columns or the first bad value.
    """
    wanted = [c for c in (mapping.date, mapping.description, mapping.amount, mapping.debit,
                          mapping.credit, mapping.currency) if c]
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in CSV: {', '.join(missing)} (found: {', '.join(df.columns)})")
    dates = _parse_dates(df[mapping.date], mapping)
    rows: list[ParsedRow] = []
    for i, (_, row) in enumerate(df.iterrows()):
        desc = " ".join(str(row[mapping.description]).split())
        try:
            amount = round(_signed_amount(row, mapping), 2)
        except ValueError as exc:
            raise ValueError(f"row {i + 2}: {exc}") from exc
        if not desc or amount == 0:
            continue
        currency = str(row[mapping.currency]).strip().upper() if mapping.currency else None
        rows.append(ParsedRow(dates.iloc[i].date(), desc, amount, currency or None))
    return rows


def row_hashes(rows: Sequence[ParsedRow]) -> list[str]:
    """Dedup hash of date + amount + description + occurrence number within the file.

    The occurrence number keeps two genuinely identical rows (two coffees on one day)
    while re-importing the same file still produces the same hashes.
    """
    seen: Counter[tuple[date, float, str]] = Counter()
    hashes = []
    for r in rows:
        key = (r.date, r.amount, r.raw_description.upper())
        occurrence = seen[key]
        seen[key] += 1
        payload = f"{r.date.isoformat()}|{r.amount:.2f}|{key[2]}|{occurrence}"
        hashes.append(hashlib.sha256(payload.encode()).hexdigest())
    return hashes


# --------------------------------------------------------------------------- storage


def _existing_hashes(session: Session, user_id: int, hashes: list[str]) -> set[str]:
    found: set[str] = set()
    for i in range(0, len(hashes), 500):
        chunk = hashes[i : i + 500]
        found |= set(session.exec(select(Transaction.hash).where(
            Transaction.user_id == user_id, col(Transaction.hash).in_(chunk))).all())
    return found


def store_rows(
    session: Session, user_id: int, rows: Sequence[ParsedRow], import_id: int | None, default_currency: str
) -> tuple[list[Transaction], int]:
    """Insert the user's rows whose hash is new; return (new transactions, duplicates skipped)."""
    hashes = row_hashes(rows)
    for _attempt in range(3):
        existing = _existing_hashes(session, user_id, hashes)
        new = [
            Transaction(
                user_id=user_id, date=r.date, raw_description=r.raw_description, merchant_clean=clean_merchant(r.raw_description),
                amount=r.amount, currency=r.currency or default_currency, import_id=import_id, hash=h,
            )
            for r, h in zip(rows, hashes) if h not in existing
        ]
        session.add_all(new)
        try:
            session.commit()
        except IntegrityError:
            # another import stored some of these rows between our check and our commit: re-check
            session.rollback()
            continue
        for t in new:
            session.refresh(t)
        return new, len(rows) - len(new)
    raise RuntimeError("could not store rows: concurrent imports kept conflicting")


# --------------------------------------------------------------------------- background job


def create_job(session: Session, user_id: int, filename: str, rows: int) -> ImportJob:
    """Create a queued import job for the user."""
    job = ImportJob(user_id=user_id, filename=filename, rows=rows)
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def _default_categorize(session: Session, txns: list[Transaction], progress: ProgressFn) -> object:
    from app.services.categorizer import categorize_transactions  # avoid import cycle

    return categorize_transactions(session, txns, progress=progress)


def run_import(
    job_id: int, rows: list[ParsedRow], default_currency: str, categorize: CategorizeFn | None = None
) -> None:
    """Background task: store rows, then categorize the new ones, updating job progress."""
    categorize = categorize or _default_categorize
    with Session(get_engine()) as session:
        job = session.get(ImportJob, job_id)
        if job is None:
            return
        try:
            job.status = JobStatus.running
            session.add(job)
            session.commit()
            new, dups = store_rows(session, job.user_id, rows, job_id, default_currency)
            job.inserted, job.duplicates, job.progress = len(new), dups, 0.05
            session.add(job)
            session.commit()

            def progress(done: int, total: int) -> None:
                job.progress = round(0.05 + 0.95 * done / max(total, 1), 3)
                session.add(job)
                session.commit()

            if new:
                categorize(session, new, progress)
            job.status, job.progress = JobStatus.done, 1.0
        except Exception as exc:  # noqa: BLE001 - surface any failure on the job
            logger.exception("import job %s failed", job_id)
            session.rollback()
            job = session.get(ImportJob, job_id)
            assert job is not None
            job.status, job.error = JobStatus.failed, f"{type(exc).__name__}: {exc}"
        session.add(job)
        session.commit()
