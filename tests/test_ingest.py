"""M3: merchant cleanup, CSV parsing, dedup hashing and the import job API."""

from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

import scripts.generate_sample_data as gen
from app.config import Settings
from app.db import get_engine, init_db
from app.models import Transaction
from app.schemas import ColumnMapping
from app.services import ingest
from tests.fakes import default_user, logged_in

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_statement.csv"


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("POS 4411 STARBUCKS #1234 LAHORE", "STARBUCKS"),
        ("PAYPAL *FOODPANDA K29XQ1", "FOODPANDA"),
        ("VISA 4512XXXXXXXX1234 KFC 221 LAHORE", "KFC"),
        ("GOOGLE *YOUTUBEPREMIUM 7HQ2", "YOUTUBEPREMIUM"),
        ("uber *trip 8f3k2", "UBER TRIP"),
        ("12345", "12345"),  # nothing left: fall back to the normalised text
    ],
)
def test_clean_merchant_examples(raw: str, clean: str) -> None:
    assert ingest.clean_merchant(raw) == clean


def test_clean_merchant_matches_generator_truth_for_every_sample_row() -> None:
    rows = gen.build_statement(Settings())
    wrong = [(r.description, r.clean) for r in rows if ingest.clean_merchant(r.description) != r.clean]
    assert wrong == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1,234.50", 1234.5), ("(1,234.50)", -1234.5), ("Rs. 500", 500.0), ("500 DR", -500.0),
     ("500-", -500.0), ("-75.25", -75.25), ("", 0.0)],
)
def test_parse_amount(value: str, expected: float) -> None:
    assert ingest.parse_amount(value) == expected


def test_guess_mapping_for_sample_and_signed_formats() -> None:
    m = ingest.guess_mapping(["Date", "Description", "Debit", "Credit", "Balance"])
    assert m == ColumnMapping(date="Date", description="Description", debit="Debit", credit="Credit")
    m2 = ingest.guess_mapping(["Txn Date", "Narration", "Amount", "Currency"])
    assert m2 is not None and m2.amount == "Amount" and m2.currency == "Currency"
    assert ingest.guess_mapping(["foo", "bar"]) is None


def test_parse_sample_statement() -> None:
    df = ingest.read_csv(SAMPLE.read_bytes())
    rows = ingest.parse_rows(df, ingest.guess_mapping(list(df.columns)))  # type: ignore[arg-type]
    truth = gen.build_statement(Settings())
    assert len(rows) == len(truth)
    assert [(r.date, r.amount) for r in rows] == [(t.date, t.amount) for t in truth]


def test_parse_signed_amount_dayfirst_and_negate() -> None:
    csv = b"When,What,Value\n05/11/2026,COFFEE,250\n06/11/2026,REFUND,-100\n07/11/2026,ZERO,0\n"
    mapping = ColumnMapping(date="When", description="What", amount="Value", dayfirst=True, negate_amount=True)
    rows = ingest.parse_rows(ingest.read_csv(csv), mapping)
    assert [(r.date.isoformat(), r.amount) for r in rows] == [("2026-11-05", -250.0), ("2026-11-06", 100.0)]


def test_ambiguous_dates_are_detected_or_refused() -> None:
    assert ingest.detect_dayfirst(["05/11/2026", "25/11/2026"]) is True
    assert ingest.detect_dayfirst(["11/05/2026", "11/25/2026"]) is False
    assert ingest.detect_dayfirst(["05/11/2026", "06/11/2026"]) is None
    assert ingest.detect_dayfirst(["2026-11-05"]) is False
    csv_text = b"Date,Description,Amount\n05/11/2026,SHOP,-10\n06/11/2026,SHOP,-20\n"
    mapping = ColumnMapping(date="Date", description="Description", amount="Amount")
    with pytest.raises(ValueError, match="ambiguous"):
        ingest.parse_rows(ingest.read_csv(csv_text), mapping)
    rows = ingest.parse_rows(ingest.read_csv(csv_text), mapping.model_copy(update={"dayfirst": True}))
    assert rows[0].date == date(2026, 11, 5)
    detected = b"Date,Description,Amount\n05/11/2026,SHOP,-10\n25/11/2026,SHOP,-20\n"
    assert ingest.parse_rows(ingest.read_csv(detected), mapping)[0].date == date(2026, 11, 5)


def test_store_rows_survives_a_concurrent_insert(monkeypatch: pytest.MonkeyPatch) -> None:
    init_db()
    rows = ingest.parse_rows(ingest.read_csv(b"Date,Description,Amount\n2026-11-05,SHOP,-10\n2026-11-06,CAFE,-5\n"),
                             ColumnMapping(date="Date", description="Description", amount="Amount"))
    with Session(get_engine()) as other:
        ingest.store_rows(other, default_user(), rows[:1], None, "PKR")  # stored by "another import"
    real = ingest._existing_hashes
    calls = []

    def stale(session, user_id, hashes):  # noqa: ANN001, ANN202 - first check misses the other import's row
        calls.append(1)
        return set() if len(calls) == 1 else real(session, user_id, hashes)

    monkeypatch.setattr(ingest, "_existing_hashes", stale)
    with Session(get_engine()) as s:
        new, dupes = ingest.store_rows(s, default_user(), rows, None, "PKR")
    assert (len(new), dupes, len(calls)) == (1, 1, 2)


def test_parse_rows_reports_missing_columns() -> None:
    with pytest.raises(ValueError, match="Amount"):
        ingest.parse_rows(ingest.read_csv(b"Date,Desc\n2026-01-01,x\n"),
                          ColumnMapping(date="Date", description="Desc", amount="Amount"))


def test_hash_keeps_identical_rows_in_one_file_but_blocks_reimport() -> None:
    init_db()
    from datetime import date
    r = ingest.ParsedRow(date(2026, 11, 1), "POS STARBUCKS #1", -650.0, None)
    with Session(get_engine()) as s:
        new, dups = ingest.store_rows(s, default_user(), [r, r], None, "PKR")
        assert (len(new), dups) == (2, 0)
        new, dups = ingest.store_rows(s, default_user(), [r, r, r], None, "PKR")
        assert (len(new), dups) == (1, 2)  # third identical row in the new file is new


def _no_llm(session: Session, txns: list[Transaction], progress) -> None:  # noqa: ANN001
    for i, t in enumerate(txns, 1):
        t.category = "Other"
        session.add(t)
        progress(i, len(txns))
    session.commit()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    async def fake_check(settings, client=None):  # noqa: ANN001, ANN202
        from app.schemas import ProviderHealth
        return ProviderHealth(provider="ollama", base_url="x", reachable=True, required_models=[], missing_models=[])

    monkeypatch.setattr("app.main.check_provider", fake_check)
    monkeypatch.setattr(ingest, "_default_categorize", _no_llm)
    from app.main import app
    return logged_in(TestClient(app))


def test_import_api_end_to_end(client: TestClient) -> None:
    with client:
        files = {"file": ("sample.csv", SAMPLE.read_bytes(), "text/csv")}
        preview = client.post("/imports/preview", files=files).json()
        assert preview["mapping"]["debit"] == "Debit" and len(preview["sample"]) == 5

        r = client.post("/imports", files=files)
        assert r.status_code == 202
        job = client.get(f"/imports/{r.json()['job_id']}").json()
        assert job["status"] == "done" and job["progress"] == 1.0
        assert job["inserted"] == job["rows"] == 303 and job["duplicates"] == 0

        again = client.get(f"/imports/{client.post('/imports', files=files).json()['job_id']}").json()
        assert again["inserted"] == 0 and again["duplicates"] == 303
        notes = client.get("/notifications").json()["items"]
        assert [n["kind"] for n in notes] == ["import_done", "import_done"]
        assert notes[0]["body"] == "0 new transactions, 303 duplicates skipped."

    with Session(get_engine()) as s:
        assert len(s.exec(select(Transaction)).all()) == 303


def test_import_api_rejects_bad_mapping(client: TestClient) -> None:
    with client:
        files = {"file": ("x.csv", b"a,b\n1,2\n", "text/csv")}
        assert client.post("/imports", files=files).status_code == 422
        bad = client.post("/imports", files=files, data={"mapping": '{"date": "a", "description": "b"}'})
        assert bad.status_code == 422 and "amount" in bad.text
