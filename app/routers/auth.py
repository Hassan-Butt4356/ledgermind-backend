"""Register, log in, log out. Every other API route needs a logged-in user."""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel import Session

from app.config import get_settings
from app.db import get_session
from app.models import User
from app.schemas import Credentials, PasswordChange, ResetConfirm, ResetRequest, TokenOut, UserOut
from app.services import auth
from app.services.ratelimit import limiter

router = APIRouter(prefix="/auth", tags=["auth"])
bearer = HTTPBearer(auto_error=False, description="the access_token from /auth/login or /auth/register")


def request_token(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str | None:
    """The bearer token from the Authorization header."""
    return creds.credentials if creds else None


def current_user(token: str | None = Depends(request_token), session: Session = Depends(get_session)) -> User:
    """Dependency: the logged-in user, or 401."""
    user = auth.user_for_token(session, token) if token else None
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "not logged in", headers={"WWW-Authenticate": "Bearer"})
    return user


def user_out(user: User) -> UserOut:
    """The account as the API shows it, with whether it is listed in ADMIN_EMAILS."""
    return UserOut(id=user.id, email=user.email, created_at=user.created_at, is_admin=user.email in get_settings().admins)


def admin_user(user: User = Depends(current_user)) -> User:
    """Dependency: the logged-in user if listed in ADMIN_EMAILS, else 403."""
    if user.email not in get_settings().admins:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "admins only")
    return user


def uid(user: User = Depends(current_user)) -> int:
    """Dependency: the logged-in user's id."""
    assert user.id is not None
    return user.id


def client_ip(request: Request) -> str:
    """The caller's address. Behind a reverse proxy run uvicorn with --proxy-headers so this is the real client."""
    return request.client.host if request.client else "unknown"


def _attempt_keys(request: Request, kind: str, email: str) -> list[tuple[str, int]]:
    s = get_settings()
    return [(f"{kind}:{email.strip().lower()}", s.login_max_attempts),
            (f"{kind}-ip:{client_ip(request)}", s.login_max_attempts_per_ip)]


def attempts_wait(request: Request, kind: str, email: str) -> int:
    """Seconds this email or IP must wait before another `kind` attempt; 0 = go ahead."""
    window = get_settings().login_window_minutes * 60
    return max(limiter.retry_after(k, n, window) for k, n in _attempt_keys(request, kind, email))


def attempt_counted(request: Request, kind: str, email: str) -> None:
    """Count one attempt (a failed login, or a reset request) against the email and the IP."""
    for key, _ in _attempt_keys(request, kind, email):
        limiter.hit(key)


def too_many(wait: int) -> HTTPException:
    """429 with Retry-After."""
    return HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                         f"too many attempts; try again in {-(-wait // 60)} minute(s)",
                         headers={"Retry-After": str(wait)})


def _login(session: Session, user: User) -> TokenOut:
    token, expires = auth.issue_token(session, user)
    return TokenOut(access_token=token, expires_at=expires, user=user_out(user))


@router.post("/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED)
def register(body: Credentials, session: Session = Depends(get_session)) -> TokenOut:
    """Create an account and log in."""
    try:
        user = auth.register(session, body.email, body.password)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _login(session, user)


@router.post("/login", response_model=TokenOut)
def login(body: Credentials, request: Request, session: Session = Depends(get_session)) -> TokenOut:
    """Exchange email and password for an access token. Too many failures: 429 with Retry-After."""
    if wait := attempts_wait(request, "login", body.email):
        raise too_many(wait)
    user = auth.authenticate(session, body.email, body.password)
    if user is None:
        attempt_counted(request, "login", body.email)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong email or password")
    limiter.clear(f"login:{body.email.strip().lower()}")
    return _login(session, user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(token: str | None = Depends(request_token), session: Session = Depends(get_session),
           _: User = Depends(current_user)) -> None:
    """Revoke the current token."""
    assert token is not None
    auth.revoke(session, token)


@router.post("/password", status_code=status.HTTP_204_NO_CONTENT)
def change_password(body: PasswordChange, request: Request, token: str | None = Depends(request_token),
                    user: User = Depends(current_user), session: Session = Depends(get_session)) -> None:
    """Change the password; every other session of the account is logged out, this one stays."""
    if wait := attempts_wait(request, "login", user.email):
        raise too_many(wait)
    try:
        auth.change_password(session, user, body.current_password, body.new_password, token or "")
    except PermissionError as exc:
        attempt_counted(request, "login", user.email)  # guessing the current password counts as a failed login
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/password-reset/request", status_code=status.HTTP_202_ACCEPTED)
def request_reset(body: ResetRequest, request: Request, background: BackgroundTasks,
                  session: Session = Depends(get_session)) -> dict[str, str]:
    """Email a one-time reset link. Same answer whether or not the account exists."""
    if wait := attempts_wait(request, "reset", body.email):
        raise too_many(wait)
    attempt_counted(request, "reset", body.email)
    if token := auth.request_reset(session, body.email):
        background.add_task(auth.send_reset_email, auth.normalise_email(body.email), token)
    return {"detail": "if an account uses this email, a reset link is on its way"}


@router.post("/password-reset/confirm", status_code=status.HTTP_204_NO_CONTENT)
def confirm_reset(body: ResetConfirm, session: Session = Depends(get_session)) -> None:
    """Set a new password with the emailed token; every session is logged out, so log in again."""
    try:
        auth.reset_password(session, body.token, body.new_password)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)) -> UserOut:
    """The logged-in account."""
    return user_out(user)


def get_owned(session: Session, model: type, row_id: int, user_id: int, what: str):  # noqa: ANN201
    """Fetch a row by id that belongs to the user; 404 otherwise (never reveal other users' ids)."""
    row = session.get(model, row_id)
    if row is None or row.user_id != user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"{what} not found")
    return row
