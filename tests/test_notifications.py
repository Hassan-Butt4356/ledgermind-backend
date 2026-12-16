"""The bell menu: unread count, marking read, and other users' notifications stay hidden."""

from fastapi.testclient import TestClient
from sqlmodel import Session

from app.db import get_engine, init_db
from app.main import app
from app.services.notifications import notify

PW = "correct horse battery"


def _login(client: TestClient, email: str) -> tuple[dict, int]:
    r = client.post("/auth/register", json={"email": email, "password": PW})
    headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
    return headers, client.get("/auth/me", headers=headers).json()["id"]


def test_notifications_read_and_isolation() -> None:
    init_db()
    client = TestClient(app)
    assert client.get("/notifications").status_code == 401
    me, my_id = _login(client, "me@example.com")
    other, other_id = _login(client, "other@example.com")
    with Session(get_engine()) as s:
        for title in ("first", "second", "third"):
            notify(s, my_id, "report_ready", title, link="/reports")
        notify(s, other_id, "import_done", "theirs")

    bell = client.get("/notifications", headers=me).json()
    assert bell["unread"] == 3 and [n["title"] for n in bell["items"]] == ["third", "second", "first"]
    newest = bell["items"][0]["id"]

    assert client.post(f"/notifications/{newest}/read", headers=other).status_code == 404  # not theirs
    assert client.post(f"/notifications/{newest}/read", headers=me).status_code == 204
    bell = client.get("/notifications", headers=me).json()
    assert bell["unread"] == 2 and bell["items"][0]["read"] is True

    assert client.post("/notifications/read-all", headers=me).status_code == 204
    assert client.get("/notifications", headers=me).json()["unread"] == 0
    assert client.get("/notifications", headers=other).json()["unread"] == 1
