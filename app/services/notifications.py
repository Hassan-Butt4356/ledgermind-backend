"""In-app notifications: background jobs write one when they finish; the bell menu reads them."""

from sqlmodel import Session

from app.models import Notification


def notify(session: Session, user_id: int, kind: str, title: str, body: str = "", link: str | None = None) -> None:
    """Store a notification for the user and commit."""
    session.add(Notification(user_id=user_id, kind=kind, title=title, body=body, link=link))
    session.commit()
