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


def test_tokens_are_signed_jwts(client: TestClient) -> None:
    import jwt as pyjwt

    from app.config import get_settings

    body = _register(client, "jwt@example.com")
    claims = pyjwt.decode(body["access_token"], auth.jwt_secret(), algorithms=["HS256"])
    assert claims["sub"] == str(body["user"]["id"]) and claims["jti"]

    forged = pyjwt.encode({**claims, "sub": "999"}, "x" * 48, algorithm="HS256")  # wrong key
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401
    unsigned = pyjwt.encode(claims, None, algorithm="none")  # alg=none is refused
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {unsigned}"}).status_code == 401
    other = pyjwt.encode({**claims, "sub": "2"}, auth.jwt_secret(), algorithm="HS256")  # jti belongs to user 1
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {other}"}).status_code == 401
    assert get_settings().jwt_secret is None  # tests run with the per-process dev key


def test_jwt_secret_must_be_long(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import ValidationError

    from app.config import Settings

    with pytest.raises(ValidationError):
        Settings(jwt_secret="short")
    assert Settings(jwt_secret="").jwt_secret is None
    assert Settings(jwt_secret="k" * 32).jwt_secret == "k" * 32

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


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_change_password_keeps_this_session_only(client: TestClient) -> None:
    t1 = _register(client, "chg@example.com")["access_token"]
    t2 = client.post("/auth/login", json={"email": "chg@example.com", "password": PW}).json()["access_token"]
    wrong = client.post("/auth/password", headers=_bearer(t1),
                        json={"current_password": "not it at all", "new_password": "brand new pass"})
    assert wrong.status_code == 400
    short = client.post("/auth/password", headers=_bearer(t1), json={"current_password": PW, "new_password": "x"})
    assert short.status_code == 422
    ok = client.post("/auth/password", headers=_bearer(t1),
                     json={"current_password": PW, "new_password": "brand new pass"})
    assert ok.status_code == 204
    assert client.get("/auth/me", headers=_bearer(t1)).status_code == 200  # this session stays
    assert client.get("/auth/me", headers=_bearer(t2)).status_code == 401  # others are logged out
    assert client.post("/auth/login", json={"email": "chg@example.com", "password": PW}).status_code == 401
    assert client.post("/auth/login", json={"email": "chg@example.com", "password": "brand new pass"}).status_code == 200


def test_password_reset_flow(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(auth, "send_reset_email", lambda email, token: sent.append((email, token)))
    old = _register(client, "rst@example.com")["access_token"]

    unknown = client.post("/auth/password-reset/request", json={"email": "ghost@example.com"})
    known = client.post("/auth/password-reset/request", json={"email": "RST@example.com"})
    assert unknown.status_code == known.status_code == 202 and unknown.json() == known.json()  # no account probing
    [(email, token)] = sent
    assert email == "rst@example.com"

    bad = client.post("/auth/password-reset/confirm", json={"token": "made-up", "new_password": "fresh password"})
    assert bad.status_code == 422
    assert client.post("/auth/password-reset/confirm",
                       json={"token": token, "new_password": "fresh password"}).status_code == 204
    assert client.get("/auth/me", headers=_bearer(old)).status_code == 401  # every session logged out
    assert client.post("/auth/login", json={"email": email, "password": "fresh password"}).status_code == 200
    again = client.post("/auth/password-reset/confirm", json={"token": token, "new_password": "another one!"})
    assert again.status_code == 422  # one use only


def test_expired_reset_token_is_refused(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.models import PasswordReset

    sent: list[str] = []
    monkeypatch.setattr(auth, "send_reset_email", lambda email, token: sent.append(token))
    _register(client, "late@example.com")
    client.post("/auth/password-reset/request", json={"email": "late@example.com"})
    with Session(get_engine()) as s:
        row = s.exec(select(PasswordReset)).one()
        row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        s.add(row)
        s.commit()
    r = client.post("/auth/password-reset/confirm", json={"token": sent[0], "new_password": "fresh password"})
    assert r.status_code == 422


def test_login_is_rate_limited(client: TestClient) -> None:
    _register(client, "rl@example.com")
    for _ in range(5):  # LOGIN_MAX_ATTEMPTS
        assert client.post("/auth/login", json={"email": "rl@example.com", "password": "nope nope"}).status_code == 401
    blocked = client.post("/auth/login", json={"email": "rl@example.com", "password": PW})
    assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) > 0  # even the right password waits
    # another account from the same IP is still allowed until the per-IP limit
    _register(client, "ok@example.com")
    assert client.post("/auth/login", json={"email": "ok@example.com", "password": PW}).status_code == 200


def test_success_clears_the_email_counter(client: TestClient) -> None:
    _register(client, "oops@example.com")
    for _ in range(4):
        client.post("/auth/login", json={"email": "oops@example.com", "password": "typo typo"})
    assert client.post("/auth/login", json={"email": "oops@example.com", "password": PW}).status_code == 200
    for _ in range(4):
        assert client.post("/auth/login", json={"email": "oops@example.com", "password": "typo"}).status_code == 401


def test_reset_requests_are_rate_limited(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "send_reset_email", lambda email, token: None)
    codes = [client.post("/auth/password-reset/request", json={"email": "spam@example.com"}).status_code
             for _ in range(6)]
    assert codes == [202] * 5 + [429]


def test_reset_email_is_logged_without_smtp(caplog: pytest.LogCaptureFixture) -> None:
    from app.config import Settings

    s = Settings(password_reset_url="https://app.example.com/reset?token={token}")
    with caplog.at_level("WARNING", logger="ledgermind.auth"):
        auth.send_reset_email("x@example.com", "tok123", s)
    assert "https://app.example.com/reset?token=tok123" in caplog.text
