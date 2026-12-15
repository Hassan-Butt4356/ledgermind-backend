"""M4: rules/cache -> RAG vote -> batched LLM -> review queue, and the correction loop."""

from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.config import Settings, get_settings
from app.db import get_engine, init_db
from app.models import Correction, Source, Transaction
from app.services import categorizer, llm, vectorstore
from app.services.categorizer import Decision, Pending
from app.services.vectorstore import Example, Neighbour
from tests.fakes import ScriptedLLM, fake_embed_texts, default_user, logged_in


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vectorstore, "embed_texts", fake_embed_texts)


def _seed(*pairs: tuple[str, str, int]) -> None:
    examples = []
    for text, cat, n in pairs:
        examples += [Example(text, cat, "seed", vectorstore.example_id("seed", text, str(i))) for i in range(n)]
    vectorstore.add_examples(examples)


def _n(cat: str, sim: float) -> Neighbour:
    return Neighbour("X", cat, sim, "seed")


def test_rag_vote_needs_similarity_and_agreement() -> None:
    s = Settings()
    assert categorizer.rag_vote([_n("Dining", 0.95)] * 4 + [_n("Groceries", 0.9)], s).category == "Dining"
    assert categorizer.rag_vote([_n("Dining", 0.85)] * 5, s) is None  # top too far
    mixed = [_n("Dining", 0.97)] * 3 + [_n("Groceries", 0.9)] * 2
    assert categorizer.rag_vote(mixed, s) is None  # only 3 of 5 agree
    outvoted = [_n("Groceries", 1.0)] + [_n("Other", 0.72)] * 4
    assert categorizer.rag_vote(outvoted, s) is None  # majority must match the top hit


def test_vectorstore_roundtrip_and_cosine() -> None:
    _seed(("STARBUCKS", "Dining", 1), ("CAREEM RIDE", "Transport", 1))
    [[top, second]] = vectorstore.query_many(["STARBUCKS"], 2)
    assert top.text == "STARBUCKS" and top.category == "Dining"
    assert top.similarity == pytest.approx(1.0, abs=1e-3) and second.similarity < 0.5
    assert get_settings().chroma_collection in [c.name for c in vectorstore._client(get_settings().chroma_dir).list_collections()]


def test_llm_retry_once_then_other_with_review(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def answer(merchant: str) -> tuple[str, float] | None:
        calls["n"] += 1
        return {"A": ("Dining", 0.9), "B": ("Food", 0.9), "C": None}[merchant]

    fake = ScriptedLLM(answer)
    monkeypatch.setattr(llm, "structured_predict", fake)
    batch = [Pending("A", "a", -1), Pending("B", "b", -1), Pending("C", "c", -1)]
    out = categorizer.llm_batch(batch, {}, Settings(), "m1")
    assert fake.calls == [["A", "B", "C"], ["B", "C"]]  # one retry, only for the failures
    assert out["A"] == Decision("Dining", 0.9, Source.llm, False, "m1", "fake")
    for m in ("B", "C"):
        assert out[m].category == "Other" and out[m].needs_review and out[m].confidence == 0.0


def test_llm_answer_for_wrong_merchant_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.schemas import CategorizationBatch, CategorizedItem

    calls: list[str] = []

    def swapped(output_cls, template, model, **v):  # noqa: ANN001, ANN003, ANN202
        calls.append(v["retry_note"])
        name = "B" if len(calls) == 1 else "A"  # first answer is echoed for the wrong merchant
        return CategorizationBatch(items=[CategorizedItem(id=0, category="Dining", merchant_clean=name,
                                                          confidence=0.9, reason="")])

    monkeypatch.setattr(llm, "structured_predict", swapped)
    out = categorizer.llm_batch([Pending("A", "a", -1)], {}, Settings(), "m")
    assert len(calls) == 2 and "expected 'A'" in calls[1]
    assert out["A"].category == "Dining" and not out["A"].needs_review


def test_llm_invalid_json_twice_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    n = {"calls": 0}

    def broken(*a, **k):  # noqa: ANN002, ANN003, ANN202
        n["calls"] += 1
        raise ValueError("not json")

    monkeypatch.setattr(llm, "structured_predict", broken)
    out = categorizer.llm_batch([Pending("A", "a", -1)], {}, Settings(), "m")
    assert n["calls"] == 2 and out["A"].category == "Other" and out["A"].needs_review


def test_low_confidence_goes_to_review(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "structured_predict", ScriptedLLM(lambda m: ("Shopping", 0.4)))
    out = categorizer.llm_batch([Pending("GADGETHUBINTL", "x", -1)], {}, Settings(), "m")
    assert out["GADGETHUBINTL"].needs_review and out["GADGETHUBINTL"].category == "Shopping"


def test_cascade_routes_each_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    init_db()
    _seed(("STARBUCKS", "Dining", 5), ("CAREEM RIDE", "Transport", 5))
    fake = ScriptedLLM(lambda m: ("Shopping", 0.95))
    monkeypatch.setattr(llm, "structured_predict", fake)
    monkeypatch.setenv("LLM_BATCH_SIZE", "1")
    get_settings.cache_clear()
    with Session(get_engine()) as s:
        txns = [
            Transaction(user_id=default_user(), date=date(2026, 11, d), raw_description=raw, merchant_clean=clean, amount=amt,
                        currency="PKR", hash=f"h{d}")
            for d, raw, clean, amt in [
                (1, "SALARY CREDIT X", "SALARY CREDIT X", 1000.0),
                (2, "POS STARBUCKS", "STARBUCKS", -800.0),
                (3, "DARAZ.PK ORDER", "DARAZ.PK ORDER", -5000.0),
                (4, "KHAADI", "KHAADI", -4000.0),
                (5, "DARAZ.PK ORDER 2", "DARAZ.PK ORDER", -3000.0),
            ]
        ]
        s.add_all(txns)
        s.commit()
        stats = categorizer.categorize_transactions(s, txns)
        by = {t.hash: t for t in s.exec(select(Transaction)).all()}
    assert (by["h1"].category, by["h1"].source) == ("Income", Source.rule)
    assert (by["h2"].category, by["h2"].source, by["h2"].model) == ("Dining", Source.rag, get_settings().embed_model)
    assert (by["h3"].category, by["h3"].source, by["h3"].model) == ("Shopping", Source.llm, get_settings().llm_model)
    assert (by["h5"].category, by["h5"].source) == ("Shopping", Source.rule)  # repeat merchant = cache
    assert by["h5"].confidence == 1.0 and by["h5"].model == get_settings().llm_model  # spec: cache hit is 1.0
    assert fake.calls == [["DARAZ.PK ORDER"], ["KHAADI"]]  # unique merchants, batch size 1
    assert stats == {"rule": 2, "rag": 1, "llm": 2}


def test_model_override_is_used_and_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = ScriptedLLM(lambda m: ("Travel", 0.9))
    monkeypatch.setattr(llm, "structured_predict", fake)
    out = categorizer.categorize_pending([Pending("PIA", "PIA", -1)], [], {}, Settings(), model="qwen3:30b-a3b")
    assert fake.models == ["qwen3:30b-a3b"] and out["PIA"].model == "qwen3:30b-a3b"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    async def ok(settings, client=None):  # noqa: ANN001, ANN202
        from app.schemas import ProviderHealth
        return ProviderHealth(provider="ollama", base_url="x", reachable=True, required_models=[], missing_models=[])

    monkeypatch.setattr("app.main.check_provider", ok)
    from app.main import app
    return logged_in(TestClient(app))


def _insert(merchant: str, category: str | None, review: bool, h: str) -> int:
    with Session(get_engine()) as s:
        t = Transaction(user_id=default_user(), date=date(2026, 11, 3), raw_description=merchant, merchant_clean=merchant, amount=-100.0,
                        currency="PKR", category=category, needs_review=review, source=Source.llm, hash=h)
        s.add(t)
        s.commit()
        s.refresh(t)
        assert t.id is not None
        return t.id


def test_correction_api_writes_audit_and_replaces_vectors(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    with client:
        _seed(("FOODPANDA", "Dining", 3))
        tid = _insert("FOODPANDA", "Other", True, "c1")
        assert len(client.get("/transactions", params={"needs_review": True}).json()) == 1

        r = client.patch(f"/transactions/{tid}", json={"category": "groceries"})
        assert r.status_code == 200
        body = r.json()
        assert body["vector_updated"] is True
        t = body["transaction"]
        assert (t["category"], t["source"], t["needs_review"], t["confidence"]) == ("Groceries", "user", False, 1.0)
        assert client.get("/transactions", params={"needs_review": True}).json() == []

        hits = vectorstore.query_many(["FOODPANDA"], 5)[0]
        assert [(h.category, h.source) for h in hits if h.text == "FOODPANDA"] == [("Groceries", "user")]

        with Session(get_engine()) as s:
            c = s.exec(select(Correction)).one()
            assert (c.old_category, c.new_category, c.transaction_id) == ("Other", "Groceries", tid)

        # the next FOODPANDA row is a cache hit on the user's correction, no LLM call
        monkeypatch.setattr(llm, "structured_predict", ScriptedLLM(lambda m: pytest.fail("LLM called")))
        tid2 = _insert("FOODPANDA", None, False, "c2")
        job = client.post("/transactions/recategorize").json()
        assert client.get(f"/imports/{job['job_id']}").json()["status"] == "done"
        with Session(get_engine()) as s:
            t2 = s.get(Transaction, tid2)
            assert t2 is not None and (t2.category, t2.source) == ("Groceries", Source.rule)

        assert client.patch(f"/transactions/{tid}", json={"category": "Food"}).status_code == 422
        assert client.patch("/transactions/9999", json={"category": "Dining"}).status_code == 404


def test_correction_survives_vector_store_outage(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    with client:
        tid = _insert("KHAADI", "Other", True, "o1")

        def down(*a, **k):  # noqa: ANN002, ANN003, ANN202
            raise ConnectionError("ollama down")

        monkeypatch.setattr(vectorstore, "upsert_correction", down)
        r = client.patch(f"/transactions/{tid}", json={"category": "Shopping"})
        assert r.status_code == 200 and r.json()["vector_updated"] is False
        assert r.json()["transaction"]["category"] == "Shopping"


def test_rules_api(client: TestClient) -> None:
    with client:
        assert [r["category"] for r in client.get("/rules").json()] == ["Income", "Rent"]
        assert client.post("/rules", json={"pattern": "(", "category": "Dining"}).status_code == 422
        assert client.post("/rules", json={"pattern": "CAFE", "category": "Food"}).status_code == 422
        r = client.post("/rules", json={"pattern": r"\bCAFE\b", "category": "Dining", "priority": 200})
        assert r.status_code == 201
        assert client.get("/rules").json()[0]["pattern"] == r"\bCAFE\b"
        assert len(client.get("/categories").json()) == 15


def test_first_categorization_auto_seeds_empty_store(monkeypatch: pytest.MonkeyPatch) -> None:
    init_db()
    monkeypatch.setattr(llm, "structured_predict", ScriptedLLM(lambda m: ("Other", 0.9)))
    assert vectorstore.count() == 0
    with Session(get_engine()) as s:
        t = Transaction(user_id=default_user(), date=date(2026, 11, 1), raw_description="X", merchant_clean="XYZ", amount=-1.0,
                        currency="PKR", hash="a1")
        s.add(t)
        s.commit()
        categorizer.categorize_transactions(s, [t])
    assert vectorstore.count() == 150


def test_seed_script_loads_train_split_and_corrections() -> None:
    from scripts import seed_vectors

    examples = seed_vectors.seed_examples()
    assert len(examples) == 150 and all(e.source == "seed" for e in examples)
    init_db()
    tid = _insert("NEWSHOP", "Other", True, "s1")
    with Session(get_engine()) as s:
        t = s.get(Transaction, tid)
        assert t is not None
        s.add(Correction(transaction_id=tid, old_category="Other", new_category="Shopping"))
        s.commit()
    n_seed, n_corr = seed_vectors.seed(reset=True)
    assert (n_seed, n_corr) == (150, 1)
    assert vectorstore.count() == 151
    seed_vectors.seed()  # idempotent: same ids replace
    assert vectorstore.count() == 151
