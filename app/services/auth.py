"""Accounts: scrypt password hashes and opaque bearer tokens (stored as SHA-256 only).

Standard library only. A token is random, shown to the client once at login, and looked
up by its hash, so a leaked database does not leak usable tokens; logout deletes it.
"""

import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone

from sqlmodel import Session, delete, select

from app.config import Settings, get_settings
from app.models import AuthToken, User

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}  # ~16 MB, tens of ms per hash


def normalise_email(email: str) -> str:
    """Lower-case and validate an email address. Raises ValueError."""
    email = email.strip().lower()
    if not _EMAIL.match(email) or len(email) > 254:
        raise ValueError("enter a valid email address")
    return email


def hash_password(password: str) -> str:
    """scrypt$<salt hex>$<hash hex>."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check of a password against hash_password's output."""
    try:
        _, salt, digest = stored.split("$")
    except ValueError:
        return False
    candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **_SCRYPT)
    return hmac.compare_digest(candidate.hex(), digest)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def register(session: Session, email: str, password: str, s: Settings | None = None) -> User:
    """Create an account. Raises ValueError for a bad email, a short password or a taken email."""
    s = s or get_settings()
    email = normalise_email(email)
    if len(password) < s.auth_min_password:
        raise ValueError(f"password must be at least {s.auth_min_password} characters")
    if session.exec(select(User).where(User.email == email)).first():
        raise ValueError("an account with this email already exists")
    user = User(email=email, password_hash=hash_password(password))
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


def authenticate(session: Session, email: str, password: str) -> User | None:
    """The user if email and password match, else None (same work either way)."""
    try:
        email = normalise_email(email)
    except ValueError:
        return None
    user = session.exec(select(User).where(User.email == email)).first()
    # hash even for unknown emails, so response time does not reveal which emails exist
    ok = verify_password(password, user.password_hash if user else _DUMMY_HASH)
    return user if user and ok else None


def issue_token(session: Session, user: User, s: Settings | None = None) -> tuple[str, datetime]:
    """Create a login token; returns (token, expires_at). Expired tokens of the user are removed."""
    s = s or get_settings()
    now = datetime.now(timezone.utc)
    session.exec(delete(AuthToken).where(AuthToken.user_id == user.id, AuthToken.expires_at < now))  # type: ignore[call-overload]
    token = secrets.token_urlsafe(32)
    expires = now + timedelta(days=s.auth_token_days)
    session.add(AuthToken(user_id=user.id, token_hash=_token_hash(token), expires_at=expires))  # type: ignore[arg-type]
    session.commit()
    return token, expires


def user_for_token(session: Session, token: str) -> User | None:
    """The user a valid, unexpired token belongs to."""
    row = session.exec(select(AuthToken).where(AuthToken.token_hash == _token_hash(token))).first()
    if row is None:
        return None
    expires = row.expires_at if row.expires_at.tzinfo else row.expires_at.replace(tzinfo=timezone.utc)
    if expires < datetime.now(timezone.utc):
        return None
    return session.get(User, row.user_id)


def revoke(session: Session, token: str) -> None:
    """Log out: delete this token."""
    session.exec(delete(AuthToken).where(AuthToken.token_hash == _token_hash(token)))  # type: ignore[call-overload]
    session.commit()


_DUMMY_HASH = hash_password(secrets.token_hex(8))
