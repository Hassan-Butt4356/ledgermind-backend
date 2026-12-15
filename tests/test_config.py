from pathlib import Path

import pytest

from app.config import Settings, get_settings

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def test_defaults_match_spec() -> None:
    s = Settings()
    assert s.llm_provider == "ollama"
    assert s.llm_model == "qwen3:4b-instruct-2507-q8_0"
    assert s.rag_sim_threshold == 0.90
    assert s.review_conf_threshold == 0.7


def test_insights_model_falls_back_to_llm_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "small:1b")
    assert Settings().insights_model == "small:1b"
    monkeypatch.setenv("LLM_MODEL_INSIGHTS", "big:30b")
    assert Settings().insights_model == "big:30b"


def test_empty_insights_model_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL_INSIGHTS", "")
    assert Settings().insights_model == Settings().llm_model


@pytest.mark.parametrize(
    ("embed", "collection"),
    [
        ("qwen3-embedding:0.6b", "labelled_qwen3-embedding_0_6b"),
        ("nomic-embed-text", "labelled_nomic-embed-text"),
    ],
)
def test_chroma_collection_depends_on_embed_model(
    monkeypatch: pytest.MonkeyPatch, embed: str, collection: str
) -> None:
    monkeypatch.setenv("EMBED_MODEL", embed)
    assert Settings().chroma_collection == collection


def test_env_example_parses_and_covers_every_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """.env.example must load cleanly (inline comments stripped) and list every field."""
    for var in ("DATABASE_URL", "CHROMA_DIR"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env").write_text(ENV_EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    get_settings.cache_clear()
    s = get_settings()
    assert s.ollama_base_url == "http://localhost:11434"
    assert s.llm_model == "qwen3:4b-instruct-2507-q8_0"
    assert s.insights_model == s.llm_model
    assert s.llm_batch_size == 15

    keys = {
        line.split("=", 1)[0].strip().lower()
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }
    assert keys == set(Settings.model_fields)


def test_debug_switches_between_container_and_host_ollama() -> None:
    from app.config import Settings

    assert Settings(_env_file=None).ollama_url == "http://localhost:11434"  # local run
    docker = {"_env_file": None, "ollama_base_url": "http://host.docker.internal:11434",
              "ollama_docker_url": "http://ollama:11434"}
    assert Settings(**docker, debug=False).ollama_url == "http://ollama:11434"
    assert Settings(**docker, debug=True).ollama_url == "http://host.docker.internal:11434"
