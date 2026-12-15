"""Accounts: scrypt password hashes, signed JWT access tokens, password reset.

An access token is a JWT (HS256, JWT_SECRET) carrying the user id, expiry and a random id
(jti). The SHA-256 of the jti is stored, so logout and password changes cancel a token at
once even though it is still validly signed; a leaked database holds no usable token.
Password reset tokens are random, stored as SHA-256, expire after PASSWORD_RESET_MINUTES
and work once.
"""

import functools
import hashlib
import hmac
import logging
import re
import secrets
import smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

import jwt
from sqlmodel import Session, delete, select

from app.config import Settings, get_settings
from app.models import AuthToken, PasswordReset, User

logger = logging.getLogger("ledgermind.auth")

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


def _aware(dt: datetime) -> datetime:
    """SQLite returns naive datetimes; they were stored as UTC."""
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def check_password(password: str, s: Settings) -> None:
    """Raises ValueError if the password is too short."""
    if len(password) < s.auth_min_password:
        raise ValueError(f"password must be at least {s.auth_min_password} characters")


def register(session: Session, email: str, password: str, s: Settings | None = None) -> User:
    """Create an account. Raises ValueError for a bad email, a short password or a taken email."""
    s = s or get_settings()
    email = normalise_email(email)
    check_password(password, s)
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


@functools.cache
def _ephemeral_secret() -> str:
    logger.warning("JWT_SECRET is not set; using a random key, so logins end when the app restarts")
    return secrets.token_urlsafe(48)


def jwt_secret(s: Settings | None = None) -> str:
    """The signing key: JWT_SECRET, or a random per-process key for local development."""
    s = s or get_settings()
    return s.jwt_secret or _ephemeral_secret()


def _claims(token: str, s: Settings | None = None, verify_exp: bool = True) -> dict | None:
    """Verified JWT claims, or None for a bad signature, a wrong algorithm or (by default) an expired token."""
    try:
        return jwt.decode(token, jwt_secret(s), algorithms=["HS256"], options={
            "require": ["sub", "jti", "exp"], "verify_exp": verify_exp})
    except jwt.PyJWTError:
        return None


def issue_token(session: Session, user: User, s: Settings | None = None) -> tuple[str, datetime]:
    """Create a login JWT; returns (token, expires_at). Expired sessions of the user are removed."""
    s = s or get_settings()
    now = datetime.now(timezone.utc)
    session.exec(delete(AuthToken).where(AuthToken.user_id == user.id, AuthToken.expires_at < now))  # type: ignore[call-overload]
    jti = secrets.token_urlsafe(24)
    expires = now + timedelta(days=s.auth_token_days)
    token = jwt.encode({"sub": str(user.id), "jti": jti, "iat": now, "exp": expires}, jwt_secret(s), algorithm="HS256")
    session.add(AuthToken(user_id=user.id, token_hash=_token_hash(jti), expires_at=expires))  # type: ignore[arg-type]
    session.commit()
    return token, expires


def _session_hash(token: str) -> str | None:
    """Stored hash for a token's session, even if the token has expired (for logout)."""
    claims = _claims(token, verify_exp=False)
    return _token_hash(claims["jti"]) if claims else None


def user_for_token(session: Session, token: str) -> User | None:
    """The user of a validly signed, unexpired JWT whose session has not been revoked."""
    claims = _claims(token)
    if claims is None:
        return None
    row = session.exec(select(AuthToken).where(AuthToken.token_hash == _token_hash(claims["jti"]))).first()
    if row is None or str(row.user_id) != claims["sub"] or _aware(row.expires_at) < datetime.now(timezone.utc):
        return None
    return session.get(User, row.user_id)


def revoke(session: Session, token: str) -> None:
    """Log out: delete this token's session."""
    if digest := _session_hash(token):
        session.exec(delete(AuthToken).where(AuthToken.token_hash == digest))  # type: ignore[call-overload]
        session.commit()


def set_password(session: Session, user: User, new_password: str, s: Settings | None = None,
                 keep_token: str | None = None) -> None:
    """Store a new password and log out every session except `keep_token`. Raises ValueError if too short."""
    s = s or get_settings()
    check_password(new_password, s)
    user.password_hash = hash_password(new_password)
    session.add(user)
    stale = delete(AuthToken).where(AuthToken.user_id == user.id)  # type: ignore[arg-type]
    if keep_token and (keep := _session_hash(keep_token)):
        stale = stale.where(AuthToken.token_hash != keep)  # type: ignore[arg-type]
    session.exec(stale)  # type: ignore[call-overload]
    session.exec(delete(PasswordReset).where(PasswordReset.user_id == user.id))  # type: ignore[call-overload]
    session.commit()


def change_password(session: Session, user: User, current: str, new: str, token: str,
                    s: Settings | None = None) -> None:
    """Change the password after checking the current one; other sessions are logged out.
    Raises PermissionError for a wrong current password, ValueError for a short new one."""
    if not verify_password(current, user.password_hash):
        raise PermissionError("current password is wrong")
    set_password(session, user, new, s, keep_token=token)


def request_reset(session: Session, email: str, s: Settings | None = None) -> str | None:
    """Create a reset token for the account with this email; None if there is no such account."""
    s = s or get_settings()
    try:
        email = normalise_email(email)
    except ValueError:
        return None
    user = session.exec(select(User).where(User.email == email)).first()
    if user is None:
        return None
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(minutes=s.password_reset_minutes)
    session.add(PasswordReset(user_id=user.id, token_hash=_token_hash(token), expires_at=expires))  # type: ignore[arg-type]
    session.commit()
    return token


def reset_password(session: Session, token: str, new_password: str, s: Settings | None = None) -> User:
    """Set a new password with a reset token; the token is used up and every session logged out.
    Raises ValueError for an unknown, used or expired token, or a short password."""
    row = session.exec(select(PasswordReset).where(PasswordReset.token_hash == _token_hash(token))).first()
    user = session.get(User, row.user_id) if row and _aware(row.expires_at) >= datetime.now(timezone.utc) else None
    if user is None:
        raise ValueError("reset link is invalid or has expired")
    set_password(session, user, new_password, s)
    return user


def send_reset_email(email: str, token: str, s: Settings | None = None) -> None:
    """Email the reset link via SMTP; without SMTP_HOST, write it to the server log (local dev)."""
    s = s or get_settings()
    link = s.password_reset_url.format(token=token) if s.password_reset_url else f"reset token: {token}"
    if not s.smtp_host:
        logger.warning("SMTP_HOST not set; password reset for %s: %s", email, link)
        return
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = "Reset your LedgerMind password", s.smtp_from, email
    msg.set_content(f"Someone asked to reset the password of this LedgerMind account.\n\n{link}\n\n"
                    f"It works once, within {s.password_reset_minutes} minutes. "
                    "If it was not you, ignore this email.")
    try:
        with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=30) as smtp:
            if s.smtp_starttls:
                smtp.starttls()
            if s.smtp_user:
                smtp.login(s.smtp_user, s.smtp_password or "")
            smtp.send_message(msg)
    except (smtplib.SMTPException, OSError):
        logger.exception("could not send the password reset email")


_DUMMY_HASH = hash_password(secrets.token_hex(8))
