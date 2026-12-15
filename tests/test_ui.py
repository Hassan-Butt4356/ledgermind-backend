"""M8: server-rendered pages and HTMX partials."""

from pathlib import Path

import pytest

from app.config import get_settings
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.db import get_engine
from app.models import Anomaly, Correction, Transaction
from app.services import ingest, llm, vectorstore
from tests.fakes import fake_embed_texts, default_user, logged_in
from tests.test_anomalies import load_sample_with_true_categories

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_statement.csv"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    async def ok(settings, client=None):  # noqa: ANN001, ANN202
        from app.schemas import ProviderHealth
        return ProviderHealth(provider="ollama", base_url="x", reachable=True, required_models=[], missing_models=[])

    monkeypatch.setattr("app.main.check_provider", ok)
    monkeypatch.setattr(vectorstore, "embed_texts", fake_embed_texts)
    from app.main import app
    return logged_in(TestClient(app))


def test_empty_dashboard_and_static(client: TestClient) -> None:
    with client:
        r = client.get("/")
        assert r.status_code == 200 and "No transactions yet" in r.text
        assert client.get("/static/vendor/htmx.min.js").status_code == 200
        assert client.get("/static/vendor/chart.umd.min.js").status_code == 200
        assert client.get("/ui/upload").status_code == 200
        assert client.get("/ui/transactions").status_code == 200


def test_dashboard_with_data(client: TestClient) -> None:
    with client:
        load_sample_with_true_categories()
        r = client.get("/", params={"month": "2026-11"})
        assert r.status_code == 200
        assert 'id="doughnut"' in r.text and 'id="trend"' in r.text and "chart-data" in r.text
        assert "Generate report" in r.text
        cards = client.post("/ui/anomalies/run", data={"month": "2026-11"}).text
        assert cards.count("<article") == 5 and "Dismiss as expected" in cards
        with Session(get_engine()) as s:
            aid = s.exec(select(Anomaly)).first().id  # type: ignore[union-attr]
        assert client.post(f"/ui/anomalies/{aid}/dismiss").text == ""
        assert client.get("/", params={"month": "2026-11"}).text.count("<article") == 4


def test_inline_category_edit(client: TestClient) -> None:
    with client:
        load_sample_with_true_categories()
        with Session(get_engine()) as s:
            t = s.exec(select(Transaction).where(Transaction.merchant_clean == "GADGETHUBINTL")).one()
        page = client.get("/ui/transactions", params={"month": "2026-11", "category": "Shopping"}).text
        assert "GADGETHUBINTL" in page
        row = client.patch(f"/ui/transactions/{t.id}", data={"category": "Entertainment"}).text
        assert row.startswith(f'<tr id="txn-{t.id}"') and "<option selected>Entertainment</option>" in row
        assert "saved" in row and "src-user" in row
        with Session(get_engine()) as s:
            assert s.exec(select(Correction)).one().new_category == "Entertainment"
        assert client.patch(f"/ui/transactions/{t.id}", data={"category": "Nope"}).status_code == 422


def test_upload_flow(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_llm(session, txns, progress):  # noqa: ANN001, ANN202
        for t in txns:
            t.category = "Other"
            session.add(t)
        session.commit()
        progress(1, 1)

    monkeypatch.setattr(ingest, "_default_categorize", no_llm)
    with client:
        preview = client.post("/ui/upload/preview", files={"file": ("s.csv", SAMPLE.read_bytes(), "text/csv")}).text
        assert "<option selected>Debit</option>" in preview and "Import and categorize" in preview
        assert "Detect (asks if ambiguous)" in preview and 'name="content"' not in preview
        token = preview.split('name="token" value="')[1].split('"')[0]
        form = {"filename": "s.csv", "token": token,
                "date": "Date", "description": "Description", "debit": "Debit", "credit": "Credit"}
        bad = client.post("/ui/upload/start", data={**form, "debit": "", "credit": ""}).text
        assert 'class="error"' in bad  # a mapping error keeps the upload so the form can be fixed
        job = client.post("/ui/upload/start", data=form).text
        assert "Import #" in job
        job_id = job.split("Import #")[1].split(" ")[0]
        done = client.get(f"/ui/imports/{job_id}").text
        assert "Done" in done and "303 new" in done and "every 1s" not in done
        gone = client.post("/ui/upload/start", data=form).text
        assert "expired" in gone  # the stashed file is deleted once its import starts


def test_upload_rejects_oversized_file(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.001")
    get_settings.cache_clear()
    with client:
        r = client.post("/imports", files={"file": ("s.csv", SAMPLE.read_bytes(), "text/csv")},
                        data={"mapping": "{}"})
        assert r.status_code == 413 and "MAX_UPLOAD_MB" in r.json()["detail"]
        page = client.post("/ui/upload/preview", files={"file": ("s.csv", SAMPLE.read_bytes(), "text/csv")}).text
        assert "the limit is" in page
    get_settings.cache_clear()


def test_insight_panel_polls_then_shows_report(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "complete", lambda p, m: "## Summary\nYou spent PKR 373,553.\n- Fine.")
    with client:
        load_sample_with_true_categories()
        assert "Generate report" in client.get("/ui/insights/2026-11").text
        client.post("/ui/insights/2026-11")
        panel = client.get("/ui/insights/2026-11").text
        assert "Every number checked" in panel and "<h3>Summary</h3>" in panel and "<li>Fine.</li>" in panel
        assert "Facts behind this report" in panel and "373,553" in panel


def test_markdown_is_escaped() -> None:
    from app.routers.ui import md_to_html
    assert md_to_html("## Hi\n<script>x</script>\n- a & b") == (
        "<h3>Hi</h3>\n<p>&lt;script&gt;x&lt;/script&gt;</p>\n<ul>\n<li>a &amp; b</li>\n</ul>")


def test_report_month_picker(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "complete", lambda p, m: "## Summary\nFine.")
    with client:
        load_sample_with_true_categories()
        page = client.get("/").text
        assert "Report: November 2026" in page and 'value="2026-09"' in page and "latest 2 months" in page
        none_ticked = client.post("/ui/insights", data={}).text
        assert "Report: October and November 2026" in none_ticked
        ticked = client.post("/ui/insights", data={"months": ["2026-09", "2026-11"]}).text
        assert "Report: September and November 2026" in ticked
        done = client.get("/ui/insights/2026-09,2026-11").text
        assert "<td>September 2026</td>" in done and "Every number checked" in done
