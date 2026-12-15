"""Accounts: register/login/logout, token checks, and that users never see each other's data."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.db import get_engine, init_db
from app.main import app
from app.models import AuthToken, Transaction
from app.services import auth, ingest
from tests.fakes import logged_in

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_statement.csv"
PW = "correct horse battery"


@pytest.fixture
def client() -> TestClient:
    init_db()
    return TestClient(app)


def _register(client: TestClient, email: str) -> dict:
    r = client.post("/auth/register", json={"email": email, "password": PW})
    assert r.status_code == 201, r.text
    return r.json()


def test_register_login_me_logout(client: TestClient) -> None:
    token = _register(client, "Ana@Example.com")["access_token"]
    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.json()["email"] == "ana@example.com"  # stored lower-case

    assert client.post("/auth/login", json={"email": "ana@example.com", "password": "wrong pass"}).status_code == 401
    assert client.post("/auth/login", json={"email": "nobody@example.com", "password": PW}).status_code == 401
    login = client.post("/auth/login", json={"email": "ANA@example.com", "password": PW})
    assert login.status_code == 200

    assert client.post("/auth/logout", headers={"Authorization": f"Bearer {token}"}).status_code == 204
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    fresh = login.json()["access_token"]  # other sessions stay logged in
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {fresh}"}).status_code == 200


@pytest.mark.parametrize(("email", "password"), [("not-an-email", PW), ("b@example.com", "short")])
def test_register_rejects_bad_input(client: TestClient, email: str, password: str) -> None:
    assert client.post("/auth/register", json={"email": email, "password": password}).status_code == 422


def test_register_rejects_duplicate_email(client: TestClient) -> None:
    _register(client, "dup@example.com")
    assert client.post("/auth/register", json={"email": "DUP@example.com", "password": PW}).status_code == 422


def test_api_needs_a_valid_token(client: TestClient) -> None:
    for path in ("/transactions", "/stats/summary", "/imports", "/rules", "/anomalies/allowlist"):
        assert client.get(path).status_code == 401, path
    assert client.get("/transactions", headers={"Authorization": "Bearer made-up"}).status_code == 401
    assert client.get("/health").status_code != 401  # health stays public


def test_expired_token_is_refused(client: TestClient) -> None:
    token = _register(client, "old@example.com")["access_token"]
    with Session(get_engine()) as s:
        row = s.exec(select(AuthToken)).one()
        assert row.token_hash != token  # only the hash is stored
        row.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        s.add(row)
        s.commit()
        assert auth.user_for_token(s, token) is None
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_html_pages_redirect_to_login(client: TestClient) -> None:
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/ui/login"
    r = client.post("/ui/register", data={"email": "web@example.com", "password": PW}, follow_redirects=False)
    assert r.status_code == 303 and "lm_token" in r.cookies
    assert client.get("/").status_code == 200  # the cookie logs the browser in
    client.post("/ui/logout")
    assert client.get("/", follow_redirects=False).status_code == 303


def test_users_see_only_their_own_data(client: TestClient) -> None:
    a_id, b_id = _register(client, "a@example.com")["user"]["id"], _register(client, "b@example.com")["user"]["id"]
    df = ingest.read_csv(SAMPLE.read_bytes())
    rows = ingest.parse_rows(df, ingest.guess_mapping(list(df.columns)))  # type: ignore[arg-type]
    with Session(get_engine()) as s:
        new_a, _ = ingest.store_rows(s, a_id, rows, None, "PKR")
        new_b, dups = ingest.store_rows(s, b_id, rows, None, "PKR")  # same statement, other account
        assert len(new_a) == len(new_b) == len(rows) and dups == 0
        a_txn = s.exec(select(Transaction).where(Transaction.user_id == a_id)).first()
        assert a_txn is not None

    a, b = logged_in(TestClient(app), a_id), logged_in(TestClient(app), b_id)
    assert {t["id"] for t in a.get("/transactions", params={"limit": 5000}).json()}.isdisjoint(
        {t["id"] for t in b.get("/transactions", params={"limit": 5000}).json()})
    assert b.patch(f"/transactions/{a_txn.id}", json={"category": "Dining"}).status_code == 404

    rule = a.post("/rules", json={"pattern": "^ZZTOP", "category": "Dining", "priority": 50}).json()
    assert rule["id"] in {r["id"] for r in a.get("/rules").json()}
    assert rule["id"] not in {r["id"] for r in b.get("/rules").json()}

    ran = a.post("/anomalies/run", params={"month": "2026-11"}).json()
    assert ran and b.get("/anomalies", params={"month": "2026-11"}).json() == []  # A's run stays A's
    assert b.patch(f"/anomalies/{ran[0]['id']}", json={"dismissed": True}).status_code == 404


def test_corrections_stay_with_their_user(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import vectorstore
    from app.services.vectorstore import Example
    from tests.fakes import fake_embed_texts

    monkeypatch.setattr(vectorstore, "embed_texts", fake_embed_texts)
    vectorstore.add_examples([Example("FOODPANDA", "Dining", "seed", vectorstore.example_id("seed", "FOODPANDA"))])
    vectorstore.upsert_correction("FOODPANDA", "Groceries", user_id=1)
    vectorstore.upsert_correction("FOODPANDA", "Shopping", user_id=1)  # replaces user 1's earlier one

    [mine] = vectorstore.query_many(["FOODPANDA"], 5, user_id=1)
    [theirs] = vectorstore.query_many(["FOODPANDA"], 5, user_id=2)
    assert [(n.category, n.source) for n in mine] == [("Shopping", "user")]  # correction hides the seed
    assert [(n.category, n.source) for n in theirs] == [("Dining", "seed")]
