"""Single gateway to the model provider (Ollama or an OpenAI-compatible API).

Every LLM and embedding call in the app goes through this module: the health
check, LlamaIndex clients built from settings, structured prediction, plain
completion and embeddings. Retry policy lives with the callers (categorizer,
insights), which know what counts as an invalid answer.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import httpx
from llama_index.core import PromptTemplate
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import LLM
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.llms.openai_like import OpenAILike
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.schemas import ProviderHealth

M = TypeVar("M", bound=BaseModel)
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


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
        return settings.ollama_base_url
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
            base_url=s.ollama_base_url,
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
            base_url=s.ollama_base_url,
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


def structured_predict(output_cls: type[M], template: str, model: str, **variables: Any) -> M:
    """Run a prompt and parse the reply into `output_cls` (JSON-schema constrained on Ollama).

    Raises ValueError (incl. pydantic.ValidationError) on unparseable output.
    """
    return get_llm(model).structured_predict(output_cls, PromptTemplate(template), **variables)


def complete(prompt: str, model: str) -> str:
    """Plain text completion."""
    return get_llm(model).complete(prompt).text.strip()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of short texts with EMBED_MODEL."""
    if not texts:
        return []
    return get_embed_model().get_text_embedding_batch(texts)


def load_prompt(name: str) -> str:
    """Read app/prompts/<name>.txt."""
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")
