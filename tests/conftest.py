"""Shared fixtures: isolated settings and a throwaway SQLite database per test."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from app.config import get_settings
from app.db import get_engine
from app.services.ratelimit import limiter


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Run each test in an empty folder (no developer .env) with its own DB."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'db' / 'test.db').as_posix()}")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    get_settings.cache_clear()
    get_engine.cache_clear()
    limiter.clear()  # attempt counters are process-wide
    yield tmp_path
    get_engine().dispose()
    get_settings.cache_clear()
    get_engine.cache_clear()
