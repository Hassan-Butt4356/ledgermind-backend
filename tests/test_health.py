import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.routers import health as health_router
from app.schemas import ProviderHealth
from app.services import llm


def _tags_transport(names: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": n} for n in names]})

    return httpx.MockTransport(handler)


async def test_check_provider_all_present() -> None:
    s = Settings(llm_model="qwen3:4b-instruct-2507-q8_0", embed_model="nomic-embed-text")
    async with httpx.AsyncClient(transport=_tags_transport(
        ["qwen3:4b-instruct-2507-q8_0", "nomic-embed-text:latest"]
    )) as client:
        result = await llm.check_provider(s, client)
    assert result.reachable and result.missing_models == []


async def test_check_provider_names_missing_models() -> None:
    s = Settings(llm_model="a:1", llm_model_insights="b:2", embed_model="emb:0.6b")
    async with httpx.AsyncClient(transport=_tags_transport(["a:1"])) as client:
        result = await llm.check_provider(s, client)
    assert result.missing_models == ["b:2", "emb:0.6b"]


async def test_check_provider_unreachable() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(boom)) as client:
        result = await llm.check_provider(Settings(), client)
    assert not result.reachable and "ConnectError" in (result.error or "")


async def test_openai_compatible_uses_models_endpoint() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        assert request.headers["Authorization"] == "Bearer k"
        return httpx.Response(200, json={"data": [{"id": "m"}, {"id": "e"}]})

    s = Settings(
        llm_provider="openai_compatible", openai_compat_base_url="http://x/v1",
        openai_compat_api_key="k", llm_model="m", embed_model="e",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await llm.check_provider(s, client)
    assert result.reachable and result.missing_models == []


def _fake_provider(missing: list[str], reachable: bool = True):  # noqa: ANN202
    async def fake(settings: Settings, client: httpx.AsyncClient | None = None) -> ProviderHealth:
        return ProviderHealth(
            provider="ollama", base_url=settings.ollama_base_url, reachable=reachable,
            required_models=llm.required_models(settings), missing_models=missing,
            error=None if reachable else "ConnectError: refused",
        )
    return fake


@pytest.fixture
def client_factory(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    def make(missing: list[str], reachable: bool = True) -> TestClient:
        fake = _fake_provider(missing, reachable)
        monkeypatch.setattr(health_router, "check_provider", fake)
        monkeypatch.setattr("app.main.check_provider", fake)
        from app.main import app
        return TestClient(app)
    return make


def test_health_ok(client_factory) -> None:  # noqa: ANN001
    with client_factory([]) as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["db"]["ok"]


def test_health_503_names_missing_model(client_factory) -> None:  # noqa: ANN001
    with client_factory(["qwen3-embedding:0.6b"]) as c:
        r = c.get("/health")
    assert r.status_code == 503
    body = r.json()
    assert body["llm"]["missing_models"] == ["qwen3-embedding:0.6b"]
    assert "ollama pull qwen3-embedding:0.6b" in body["message"]


def test_health_503_when_unreachable(client_factory) -> None:  # noqa: ANN001
    with client_factory([], reachable=False) as c:
        r = c.get("/health")
    assert r.status_code == 503
    assert "Cannot reach ollama" in r.json()["message"]
