"""Admin LLM usage: who may see it, how calls are recorded, and the aggregates."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from llama_index.core.llms import MockLLM
from sqlmodel import Session, select

from app.config import get_settings
from app.db import get_engine, init_db
from app.main import app
from app.models import LlmCall, utcnow
from app.services import llm, usage

PW = "correct horse battery"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("ADMIN_EMAILS", " Boss@Example.com , ops@example.com")
    get_settings.cache_clear()
    init_db()
    return TestClient(app)


def _login(client: TestClient, email: str) -> dict:
    r = client.post("/auth/register", json={"email": email, "password": PW})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_only_admins_see_llm_usage(client: TestClient) -> None:
    assert client.get("/admin/llm").status_code == 401
    user = _login(client, "someone@example.com")
    assert client.get("/admin/llm", headers=user).status_code == 403
    assert client.get("/auth/me", headers=user).json()["is_admin"] is False

    boss = _login(client, "boss@example.com")  # ADMIN_EMAILS is matched case- and space-insensitively
    assert client.get("/auth/me", headers=boss).json()["is_admin"] is True
    r = client.get("/admin/llm?days=7", headers=boss)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["days"] == 7 and len(body["daily"]) == 7
    assert body["user_count"] == 2
    assert client.get("/admin/llm?days=0", headers=boss).status_code == 422


def test_calls_are_recorded_without_prompt_text(monkeypatch: pytest.MonkeyPatch) -> None:
    init_db()
    monkeypatch.setattr(llm, "get_llm", lambda model: MockLLM(max_tokens=5))
    llm.complete("secret statement text", "m1", purpose="report")

    class Broken:
        def structured_predict(self, *a, **k):  # noqa: ANN002, ANN003, ANN202
            raise ValueError("not json")

    monkeypatch.setattr(llm, "get_llm", lambda model: Broken())
    with pytest.raises(ValueError):
        llm.structured_predict(SimpleNamespace, "x", "m2")

    with Session(get_engine()) as s:
        rows = s.exec(select(LlmCall).order_by(LlmCall.id)).all()
    assert [(r.purpose, r.model, r.status) for r in rows] == [("report", "m1", "ok"), ("categorize", "m2", "invalid")]
    assert "not json" in (rows[1].error or "")
    assert all("secret" not in (r.error or "") for r in rows)


def test_token_counts_from_either_provider() -> None:
    assert llm.token_counts({"prompt_eval_count": 120, "eval_count": 30}) == (120, 30)  # Ollama
    usage_obj = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3))
    assert llm.token_counts(usage_obj) == (7, 3)  # OpenAI-compatible
    assert llm.token_counts(None) == (None, None)


def test_overview_aggregates() -> None:
    init_db()
    now = utcnow()
    with Session(get_engine()) as s:
        for ms, status, out in [(1000, "ok", 50), (3000, "ok", 150), (500, "invalid", None), (9000, "error", None)]:
            s.add(LlmCall(purpose="categorize", model="m", status=status, latency_ms=ms, output_tokens=out,
                          prompt_tokens=10 if out else None, created_at=now))
        s.add(LlmCall(purpose="embed", model="e", status="ok", latency_ms=200, items=40, created_at=now))
        s.add(LlmCall(purpose="report", model="m", status="ok", latency_ms=1, created_at=now - timedelta(days=40)))
        s.commit()
        o = usage.overview(s, get_settings(), 30)

    assert o.totals.calls == 5  # the 40-day-old call is outside the window
    assert (o.totals.ok, o.totals.invalid, o.totals.errors) == (3, 1, 1)
    assert o.totals.p95_ms == 9000 and o.totals.prompt_tokens == 20
    assert o.totals.tokens_per_s == 50.0  # 200 output tokens over the 4 s of calls that reported them
    assert [b.key for b in o.by_purpose] == ["categorize", "embed"]
    assert next(b for b in o.by_purpose if b.key == "embed").items == 40
    assert o.daily[-1].calls == 5 and o.daily[-1].failed == 2
    assert sorted(f.status for f in o.recent_failures) == ["error", "invalid"]


def test_percentile() -> None:
    assert usage.percentile([], 0.95) is None
    assert usage.percentile([5], 0.95) == 5
    assert usage.percentile(list(range(1, 101)), 0.95) == 95
