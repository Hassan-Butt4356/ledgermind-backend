"""The bell menu: list the user's notifications, mark them read."""

from fastapi import APIRouter, Depends, status
from sqlmodel import Session, col, func, select, update

from app.db import get_session
from app.models import Notification
from app.routers.auth import get_owned, uid
from app.schemas import NotificationList, NotificationOut

router = APIRouter(prefix="/notifications", tags=["notifications"])

LIMIT = 30


@router.get("", response_model=NotificationList)
def list_notifications(session: Session = Depends(get_session), user_id: int = Depends(uid)) -> NotificationList:
    """The newest notifications and how many are unread."""
    items = session.exec(select(Notification).where(Notification.user_id == user_id)
                         .order_by(col(Notification.id).desc()).limit(LIMIT)).all()
    unread = session.exec(select(func.count()).select_from(Notification)
                          .where(Notification.user_id == user_id, col(Notification.read).is_(False))).one()
    return NotificationList(unread=unread, items=[NotificationOut.model_validate(n, from_attributes=True) for n in items])


@router.post("/read-all", status_code=status.HTTP_204_NO_CONTENT)
def read_all(session: Session = Depends(get_session), user_id: int = Depends(uid)) -> None:
    """Mark every notification read."""
    session.exec(update(Notification).where(col(Notification.user_id) == user_id).values(read=True))  # type: ignore[call-overload]
    session.commit()


@router.post("/{notification_id}/read", status_code=status.HTTP_204_NO_CONTENT)
def read_one(notification_id: int, session: Session = Depends(get_session), user_id: int = Depends(uid)) -> None:
    """Mark one notification read."""
    n = get_owned(session, Notification, notification_id, user_id, "notification")
    n.read = True
    session.add(n)
    session.commit()
