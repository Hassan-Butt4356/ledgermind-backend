"""M6: every planted anomaly is detected, nothing else fires, severity, dismiss + allow-list."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

import scripts.generate_sample_data as gen
from app.config import Settings
from app.db import get_engine, init_db
from app.models import AllowList, Source, Transaction
from app.services import anomalies, ingest
from tests.fakes import default_user, logged_in

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_statement.csv"

EXPECTED_NOV = {
    ("duplicate_charge", "SPOTIFY"),
    ("subscription_price_hike", "NETFLIX.COM"),
    ("new_merchant_large", "GADGETHUBINTL"),
    ("amount_outlier", "KOLACHI RESTAURANT"),
    ("category_surge", "Entertainment"),
}


def load_sample_with_true_categories() -> None:
    """Import the sample CSV through ingest, then apply the generator's ground-truth categories."""
    init_db()
    df = ingest.read_csv(SAMPLE.read_bytes())
    rows = ingest.parse_rows(df, ingest.guess_mapping(list(df.columns)))  # type: ignore[arg-type]
    truth = {(r.date, r.amount, r.description): r.category for r in gen.build_statement(Settings())}
    with Session(get_engine()) as s:
        new, _ = ingest.store_rows(s, default_user(), rows, None, "PKR")
        for t in new:
            t.category, t.source, t.confidence = truth[(t.date, t.amount, t.raw_description)], Source.rule, 1.0
            s.add(t)
        s.commit()


def keys(flags: list[anomalies.Flag]) -> set[tuple[str, str]]:
    return {(f.type, f.category if f.type == "category_surge" else f.merchant) for f in flags}  # type: ignore[misc]


@pytest.fixture
def frame():  # noqa: ANN201
    load_sample_with_true_categories()
    with Session(get_engine()) as s:
        return anomalies.load_frame(s, default_user())


def test_every_planted_anomaly_is_detected_and_nothing_else(frame) -> None:  # noqa: ANN001
    assert keys(anomalies.detect(frame, "2026-11", Settings())) == EXPECTED_NOV


def test_months_without_planted_anomalies_are_clean(frame) -> None:  # noqa: ANN001
    assert anomalies.detect(frame, "2026-10", Settings()) == []
    assert anomalies.detect(frame, "2026-09", Settings()) == []  # cold start: no history


def test_detector_evidence(frame) -> None:  # noqa: ANN001
    by = {f.type: f for f in anomalies.detect(frame, "2026-11", Settings())}
    assert by["subscription_price_hike"].details["previous_amount"] == 1100.0
    assert by["subscription_price_hike"].details["increase_pct"] == 36.3
    assert by["duplicate_charge"].details["hours_apart"] == 24
    assert by["amount_outlier"].details["robust_z"] > Settings().anomaly_z_threshold
    nm = by["new_merchant_large"].details
    assert nm["amount"] > nm["category_percentile_amount"]
    assert by["category_surge"].details["ratio"] > Settings().surge_ratio


def test_thresholds_come_from_settings(frame, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    strict = Settings(price_hike_pct=50, surge_ratio=5, anomaly_z_threshold=100)
    got = keys(anomalies.detect(frame, "2026-11", strict))
    assert ("subscription_price_hike", "NETFLIX.COM") not in got
    assert ("category_surge", "Entertainment") not in got
    assert ("amount_outlier", "KOLACHI RESTAURANT") not in got


def test_severity_buckets() -> None:
    s = Settings()
    amounts = anomalies.np.array([100.0, 200.0, 300.0, 400.0])
    hi = anomalies.Flag("x", 1.0, 400.0)
    lo = anomalies.Flag("x", 0.2, 100.0)
    assert anomalies.severity(hi, amounts, s) == (anomalies.Severity.high, 1.0)
    assert anomalies.severity(lo, amounts, s)[0] == anomalies.Severity.low


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    async def ok(settings, client=None):  # noqa: ANN001, ANN202
        from app.schemas import ProviderHealth
        return ProviderHealth(provider="ollama", base_url="x", reachable=True, required_models=[], missing_models=[])

    monkeypatch.setattr("app.main.check_provider", ok)
    from app.main import app
    return logged_in(TestClient(app))


def test_api_run_list_dismiss_and_allow_list(client: TestClient) -> None:
    with client:
        load_sample_with_true_categories()
        flagged = client.post("/anomalies/run", params={"month": "2026-11"}).json()
        assert {(a["type"], a["details"].get("merchant") or a["details"]["category"]) for a in flagged} == EXPECTED_NOV
        assert all(a["severity"] in {"low", "medium", "high"} for a in flagged)
        assert flagged == sorted(flagged, key=lambda a: ({"high": 0, "medium": 1, "low": 2}[a["severity"]], -a["score"]))

        # re-running replaces, not duplicates
        assert len(client.post("/anomalies/run", params={"month": "2026-11"}).json()) == 5
        assert len(client.get("/anomalies", params={"month": "2026-11"}).json()) == 5

        dup = next(a for a in flagged if a["type"] == "duplicate_charge")
        surge = next(a for a in flagged if a["type"] == "category_surge")
        assert client.patch(f"/anomalies/{dup['id']}", json={}).json()["dismissed"] is True
        client.patch(f"/anomalies/{surge['id']}", json={})

        rerun = client.post("/anomalies/run", params={"month": "2026-11"}).json()
        assert {a["type"] for a in rerun} == EXPECTED_TYPES_AFTER_DISMISS
        listed = client.get("/anomalies", params={"month": "2026-11", "include_dismissed": True}).json()
        assert sum(a["dismissed"] for a in listed) == 2

        with Session(get_engine()) as s:
                allow = {(a.merchant_clean, a.category, a.anomaly_type, a.month)
                     for a in s.exec(select(AllowList)).all()}
        assert allow == {("SPOTIFY", None, "duplicate_charge", None),
                         (None, "Entertainment", "category_surge", "2026-11")}  # surges: that month only

        assert client.get("/anomalies", params={"month": "2026-13"}).status_code == 422
        assert client.patch("/anomalies/999", json={}).status_code == 404


def test_undismiss_and_allowlist_api_remove_the_entry(client: TestClient) -> None:
    with client:
        load_sample_with_true_categories()
        flagged = client.post("/anomalies/run", params={"month": "2026-11"}).json()
        dup = next(a for a in flagged if a["type"] == "duplicate_charge")
        hike = next(a for a in flagged if a["type"] == "subscription_price_hike")
        client.patch(f"/anomalies/{dup['id']}", json={})
        client.patch(f"/anomalies/{hike['id']}", json={})
        entries = client.get("/anomalies/allowlist").json()
        assert {e["anomaly_id"] for e in entries} == {dup["id"], hike["id"]}

        # undismiss removes its allow-list entry, so the flag comes back on the next run
        assert client.patch(f"/anomalies/{dup['id']}", json={"dismissed": False}).json()["dismissed"] is False
        assert [e["anomaly_id"] for e in client.get("/anomalies/allowlist").json()] == [hike["id"]]
        # deleting an entry un-dismisses the anomaly that created it
        entry = client.get("/anomalies/allowlist").json()[0]
        assert client.delete(f"/anomalies/allowlist/{entry['id']}").status_code == 204
        assert client.get("/anomalies/allowlist").json() == []
        assert client.delete(f"/anomalies/allowlist/{entry['id']}").status_code == 404
        rerun = client.post("/anomalies/run", params={"month": "2026-11"}).json()
        assert {(a["type"], a["details"].get("merchant") or a["details"]["category"]) for a in rerun} == EXPECTED_NOV


def test_surge_dismissal_covers_only_its_month() -> None:
    init_db()
    with Session(get_engine()) as s:
        s.add(AllowList(user_id=default_user(), category="Entertainment", anomaly_type="category_surge", month="2026-11"))
        s.commit()
        allow = s.exec(select(AllowList)).all()
    flag = anomalies.Flag("category_surge", 1.0, 100.0, category="Entertainment")
    assert anomalies.is_allowed(flag, allow, "2026-11")
    assert not anomalies.is_allowed(flag, allow, "2026-12")


def test_rerun_keeps_explanations_of_unchanged_flags() -> None:
    load_sample_with_true_categories()
    with Session(get_engine()) as s:
        first = anomalies.run_detectors(s, default_user(), "2026-11")
        for a in first:
            a.explanation, a.model = f"why {a.type}", "m"
            s.add(a)
        s.commit()
        again = anomalies.run_detectors(s, default_user(), "2026-11")
        assert {(a.type, a.explanation, a.model) for a in again} == {(a.type, f"why {a.type}", "m") for a in first}


def test_recurring_needs_stable_amount_or_bill_category(frame) -> None:  # noqa: ANN001
    recurring = {r["merchant"] for r in anomalies.recurring_merchants(frame, "2026-11", Settings())}
    assert {"NETFLIX.COM", "SPOTIFY", "STANDING ORDER RENT FLAT", "LESCO ELECTRICITY BILL"} <= recurring
    assert "GREEN VALLEY" not in recurring and "EDHI FOUNDATION DONATION" not in recurring


EXPECTED_TYPES_AFTER_DISMISS = {"subscription_price_hike", "new_merchant_large", "amount_outlier"}


def test_uncategorized_rows_do_not_break_detectors() -> None:
    init_db()
    from datetime import date
    with Session(get_engine()) as s:
        s.add(Transaction(user_id=default_user(), date=date(2026, 11, 1), raw_description="X", merchant_clean="X", amount=-5.0,
                          currency="PKR", hash="u1"))
        s.commit()
        assert anomalies.run_detectors(s, default_user(), "2026-11") == []


def test_outlier_check_skips_first_month_and_bills(frame) -> None:  # noqa: ANN001
    from app.taxonomy import BILL_CATEGORIES
    s = Settings()
    assert anomalies.detect_amount_outliers(frame, "2026-09", s) == []  # first month of data
    loose = s.model_copy(update={"anomaly_z_threshold": 0.5, "anomaly_min_history": 1})
    flags = anomalies.detect_amount_outliers(frame, "2026-11", loose)
    assert flags and not any(f.category in BILL_CATEGORIES for f in flags)


def test_history_months_raise_no_false_alarms() -> None:
    """With the 4-month history file loaded too, only one real outlier (a 3x ride) appears before November."""
    init_db()
    truth = {(r.date, r.amount, r.description): r.category
             for r in gen.build_statement(Settings()) + gen.build_history(Settings())}
    with Session(get_engine()) as s:
        for path in (SAMPLE.with_name("sample_history.csv"), SAMPLE):
            df = ingest.read_csv(path.read_bytes())
            new, _ = ingest.store_rows(s, default_user(), ingest.parse_rows(df, ingest.guess_mapping(list(df.columns))), None, "PKR")
            for t in new:
                t.category, t.source, t.confidence = truth[(t.date, t.amount, t.raw_description)], Source.rule, 1.0
                s.add(t)
            s.commit()
        early = {m: keys(anomalies.detect(anomalies.load_frame(s, default_user()), m, Settings()))
                 for m in ("2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10")}
        nov = keys(anomalies.detect(anomalies.load_frame(s, default_user()), "2026-11", Settings()))
    assert early == {"2026-05": set(), "2026-06": {("amount_outlier", "CAREEM RIDE")}, "2026-07": set(),
                     "2026-08": set(), "2026-09": set(), "2026-10": set()}
    assert nov == EXPECTED_NOV
