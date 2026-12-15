"""Test doubles: deterministic embeddings and a scriptable LLM."""

import hashlib
import math
import re
from collections.abc import Callable

from app.schemas import CategorizationBatch, CategorizedItem

DIM = 256


def trigram_embedding(text: str) -> list[float]:
    """Hash character trigrams into a unit vector: similar strings get high cosine."""
    v = [0.0] * DIM
    t = f"  {text.upper()}  "
    for i in range(len(t) - 2):
        h = int(hashlib.md5(t[i : i + 3].encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def fake_embed_texts(texts: list[str]) -> list[list[float]]:
    return [trigram_embedding(t) for t in texts]


ITEM_RE = re.compile(r'id=(\d+) \| merchant="([^"]*)"')


class ScriptedLLM:
    """Replaces llm.structured_predict. `answer(merchant) -> (category, confidence)`."""

    def __init__(self, answer: Callable[[str], tuple[str, float] | None]) -> None:
        self.answer = answer
        self.calls: list[list[str]] = []
        self.models: list[str] = []

    def __call__(self, output_cls, template: str, model: str, **variables):  # noqa: ANN001, ANN204
        items = ITEM_RE.findall(variables["transactions"])
        self.calls.append([m for _, m in items])
        self.models.append(model)
        out = []
        for idx, merchant in items:
            ans = self.answer(merchant)
            if ans is not None:
                out.append(CategorizedItem(id=int(idx), category=ans[0], merchant_clean=merchant,
                                           confidence=ans[1], reason="fake"))
        return CategorizationBatch(items=out)


# --------------------------------------------------------------------------- accounts

DEFAULT_EMAIL = "owner@example.com"


def default_user() -> int:
    """Id of the test account that owns sample data (created on first use, after init_db)."""
    from sqlmodel import Session, select

    from app.db import get_engine, init_db
    from app.models import User
    from app.services import auth

    init_db()
    with Session(get_engine()) as s:
        user = s.exec(select(User).where(User.email == DEFAULT_EMAIL)).first()
        if user is None:
            user = auth.register(s, DEFAULT_EMAIL, "correct horse battery")
        assert user.id is not None
        return user.id


def logged_in(client, user_id: int | None = None):  # noqa: ANN001, ANN201
    """Log a TestClient in as the user (bearer header for the API, cookie for the HTML pages)."""
    from sqlmodel import Session

    from app.db import get_engine
    from app.models import User
    from app.routers.auth import COOKIE
    from app.services import auth

    uid = user_id or default_user()
    with Session(get_engine()) as s:
        user = s.get(User, uid)
        assert user is not None
        token, _ = auth.issue_token(s, user)
    client.headers["Authorization"] = f"Bearer {token}"
    client.cookies.set(COOKIE, token)
    return client
