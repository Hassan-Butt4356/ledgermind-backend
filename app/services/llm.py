"""Single gateway to the model provider (Ollama or an OpenAI-compatible API).

Every LLM and embedding call in the app goes through this module: the health
check, LlamaIndex clients built from settings, structured prediction, plain
completion and embeddings. Retry policy lives with the callers (categorizer,
insights), which know what counts as an invalid answer.

Each call is also recorded in `llm_calls` (purpose, model, status, latency, token counts)
for the admin usage page; prompts and answers are never stored.
"""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import httpx
from llama_index.core import PromptTemplate
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.event_handlers import BaseEventHandler
from llama_index.core.instrumentation.events import BaseEvent
from llama_index.core.instrumentation.events.llm import LLMChatEndEvent, LLMCompletionEndEvent
from llama_index.core.llms import LLM
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.llms.openai_like import OpenAILike
from pydantic import BaseModel
from sqlmodel import Session

from app.config import Settings, get_settings
from app.models import LlmCall
from app.schemas import ProviderHealth

M = TypeVar("M", bound=BaseModel)
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
log = logging.getLogger(__name__)


def required_models(settings: Settings) -> list[str]:
    """Every model named in the config that must be available, without duplicates."""
    names = [settings.llm_model, settings.insights_model, settings.embed_model]
    return list(dict.fromkeys(names))


def _normalise(name: str) -> str:
    """Ollama lists untagged models as `name:latest`; compare on that form."""
    return name if ":" in name else f"{name}:latest"


def find_missing(required: list[str], available: set[str]) -> list[str]:
    """Return the required model names that are not in `available`."""
    have = {_normalise(n) for n in available} | available
    return [m for m in required if m not in available and _normalise(m) not in have]


def provider_base_url(settings: Settings) -> str | None:
    """Base URL of the configured provider."""
    if settings.llm_provider == "ollama":
        return settings.ollama_url
    return settings.openai_compat_base_url


async def list_available_models(settings: Settings, client: httpx.AsyncClient) -> set[str]:
    """Ask the provider which models it can serve.

    Ollama: GET {base}/api/tags. OpenAI-compatible: GET {base}/models.
    Raises httpx.HTTPError or ValueError on failure.
    """
    base = provider_base_url(settings)
    if not base:
        raise ValueError("OPENAI_COMPAT_BASE_URL is not set")
    base = base.rstrip("/")
    if settings.llm_provider == "ollama":
        resp = await client.get(f"{base}/api/tags")
        resp.raise_for_status()
        return {m["name"] for m in resp.json().get("models", [])}
    headers = {}
    if settings.openai_compat_api_key:
        headers["Authorization"] = f"Bearer {settings.openai_compat_api_key}"
    resp = await client.get(f"{base}/models", headers=headers)
    resp.raise_for_status()
    return {m["id"] for m in resp.json().get("data", [])}


async def check_provider(
    settings: Settings, client: httpx.AsyncClient | None = None
) -> ProviderHealth:
    """Check the provider is reachable and every configured model is available."""
    required = required_models(settings)
    base = provider_base_url(settings)
    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=settings.health_timeout_s)
    try:
        available = await list_available_models(settings, client)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return ProviderHealth(
            provider=settings.llm_provider,
            base_url=base,
            reachable=False,
            required_models=required,
            missing_models=required,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if owns_client:
            await client.aclose()
    return ProviderHealth(
        provider=settings.llm_provider,
        base_url=base,
        reachable=True,
        required_models=required,
        missing_models=find_missing(required, available),
    )


# --------------------------------------------------------------------------- clients


@lru_cache(maxsize=8)
def get_llm(model: str) -> LLM:
    """Return a LlamaIndex LLM for `model` on the configured provider (cached per model)."""
    s = get_settings()
    if s.llm_provider == "ollama":
        return Ollama(
            model=model,
            base_url=s.ollama_url,
            temperature=s.llm_temperature,
            context_window=s.llm_num_ctx,
            request_timeout=float(s.llm_timeout_s),
            thinking=s.llm_thinking,
        )
    if not s.openai_compat_base_url:
        raise ValueError("LLM_PROVIDER=openai_compatible needs OPENAI_COMPAT_BASE_URL")
    return OpenAILike(
        model=model,
        api_base=s.openai_compat_base_url,
        api_key=s.openai_compat_api_key or "none",
        temperature=s.llm_temperature,
        context_window=s.llm_num_ctx,
        timeout=float(s.llm_timeout_s),
        is_chat_model=True,
        is_function_calling_model=False,
    )


@lru_cache(maxsize=2)
def get_embed_model() -> BaseEmbedding:
    """Return the embedding model named by EMBED_MODEL on the configured provider."""
    s = get_settings()
    if s.llm_provider == "ollama":
        return OllamaEmbedding(
            model_name=s.embed_model,
            base_url=s.ollama_url,
            client_kwargs={"timeout": float(s.llm_timeout_s)},
        )
    return OpenAILikeEmbedding(
        model_name=s.embed_model,
        api_base=s.openai_compat_base_url,
        api_key=s.openai_compat_api_key or "none",
        timeout=float(s.llm_timeout_s),
    )


def reset_clients() -> None:
    """Drop cached clients (after settings change, e.g. in tests or the eval script)."""
    get_llm.cache_clear()
    get_embed_model.cache_clear()


# --------------------------------------------------------------------------- usage recording

# token counts reported by the provider for the call running in this context
_usage: ContextVar[list[tuple[int | None, int | None]] | None] = ContextVar("llm_usage", default=None)


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def token_counts(raw: Any) -> tuple[int | None, int | None]:
    """(prompt, output) tokens from a provider response: OpenAI `usage`, or Ollama's eval counts."""
    usage = _field(raw, "usage")
    if usage is not None:
        return _field(usage, "prompt_tokens"), _field(usage, "completion_tokens")
    return _field(raw, "prompt_eval_count"), _field(raw, "eval_count")


class _UsageHandler(BaseEventHandler):
    """LlamaIndex emits an end event with the raw response for every chat/completion call,
    including the one inside structured_predict, whose result alone has no token counts."""

    @classmethod
    def class_name(cls) -> str:
        return "LedgerMindUsage"

    def handle(self, event: BaseEvent, **kwargs: Any) -> None:
        sink = _usage.get()
        if sink is not None and isinstance(event, (LLMChatEndEvent, LLMCompletionEndEvent)) and event.response:
            sink.append(token_counts(event.response.raw))


get_dispatcher().add_event_handler(_UsageHandler())


def _sum(values: list[int | None]) -> int | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def record_call(row: LlmCall) -> None:
    """Store one call; a failure here is logged and never breaks the LLM call itself."""
    from app.db import get_engine  # late import: app.db imports the models at load time

    try:
        with Session(get_engine()) as session:
            session.add(row)
            session.commit()
    except Exception:  # noqa: BLE001 - observability must not take the app down
        log.warning("could not record an LLM call", exc_info=True)


@contextmanager
def _observed(purpose: str, model: str, items: int = 1) -> Iterator[None]:
    """Time the call, classify how it ended and record it with the provider's token counts."""
    sink: list[tuple[int | None, int | None]] = []
    reset = _usage.set(sink)
    started = time.perf_counter()
    status, error = "ok", None
    try:
        yield
    except ValueError as exc:  # unparseable or schema-invalid answer
        status, error = "invalid", f"{type(exc).__name__}: {exc}"[:300]
        raise
    except Exception as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"[:300]
        raise
    finally:
        _usage.reset(reset)
        record_call(LlmCall(
            purpose=purpose, model=model, status=status, error=error, items=items,
            latency_ms=round((time.perf_counter() - started) * 1000),
            prompt_tokens=_sum([p for p, _ in sink]), output_tokens=_sum([o for _, o in sink]),
        ))


# --------------------------------------------------------------------------- calls


def structured_predict(output_cls: type[M], template: str, model: str, **variables: Any) -> M:
    """Run a prompt and parse the reply into `output_cls` (JSON-schema constrained on Ollama).

    Raises ValueError (incl. pydantic.ValidationError) on unparseable output.
    """
    with _observed("categorize", model):
        return get_llm(model).structured_predict(output_cls, PromptTemplate(template), **variables)


def complete(prompt: str, model: str, purpose: str = "other") -> str:
    """Plain text completion. `purpose` labels the call on the admin usage page."""
    with _observed(purpose, model):
        return get_llm(model).complete(prompt).text.strip()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of short texts with EMBED_MODEL."""
    if not texts:
        return []
    with _observed("embed", get_settings().embed_model, items=len(texts)):
        return get_embed_model().get_text_embedding_batch(texts)


def load_prompt(name: str) -> str:
    """Read app/prompts/<name>.txt."""
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")
