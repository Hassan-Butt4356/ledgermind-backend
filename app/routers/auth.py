"""Register, log in, log out. Every other API route needs a logged-in user."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel import Session

from app.db import get_session
from app.models import User
from app.schemas import Credentials, TokenOut, UserOut
from app.services import auth

router = APIRouter(prefix="/auth", tags=["auth"])
bearer = HTTPBearer(auto_error=False, description="the access_token from /auth/login or /auth/register")
COOKIE = "lm_token"  # the built-in HTML pages keep the token in this cookie


def request_token(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str | None:
    """The bearer token from the Authorization header, else from the cookie."""
    return creds.credentials if creds else request.cookies.get(COOKIE)


def current_user(token: str | None = Depends(request_token), session: Session = Depends(get_session)) -> User:
    """Dependency: the logged-in user, or 401."""
    user = auth.user_for_token(session, token) if token else None
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "not logged in", headers={"WWW-Authenticate": "Bearer"})
    return user


def uid(user: User = Depends(current_user)) -> int:
    """Dependency: the logged-in user's id."""
    assert user.id is not None
    return user.id


def _login(session: Session, user: User) -> TokenOut:
    token, expires = auth.issue_token(session, user)
    return TokenOut(access_token=token, expires_at=expires, user=UserOut.model_validate(user, from_attributes=True))


@router.post("/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED)
def register(body: Credentials, session: Session = Depends(get_session)) -> TokenOut:
    """Create an account and log in."""
    try:
        user = auth.register(session, body.email, body.password)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _login(session, user)


@router.post("/login", response_model=TokenOut)
def login(body: Credentials, session: Session = Depends(get_session)) -> TokenOut:
    """Exchange email and password for an access token."""
    user = auth.authenticate(session, body.email, body.password)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong email or password")
    return _login(session, user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(token: str | None = Depends(request_token), session: Session = Depends(get_session),
           _: User = Depends(current_user)) -> None:
    """Revoke the current token."""
    assert token is not None
    auth.revoke(session, token)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)) -> User:
    """The logged-in account."""
    return user


def get_owned(session: Session, model: type, row_id: int, user_id: int, what: str):  # noqa: ANN201
    """Fetch a row by id that belongs to the user; 404 otherwise (never reveal other users' ids)."""
    row = session.get(model, row_id)
    if row is None or row.user_id != user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"{what} not found")
    return row
