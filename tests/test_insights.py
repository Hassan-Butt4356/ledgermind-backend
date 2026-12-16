"""M7: facts, number validator, retry, template fallback, anomaly explanations, API."""

import csv
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.config import Settings, get_settings
from app.db import get_engine
from app.models import Anomaly
from app.services import insights, llm
from app.services.facts import build_facts
from tests.fakes import default_user, logged_in
from tests.test_anomalies import load_sample_with_true_categories

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_statement.csv"
FACTS = {"month": "2026-11", "spending": 373553.0, "income": 390700.0, "savings_rate_pct": 4.4,
         "anomalies": [{"merchant": "NETFLIX.COM", "amount": 1499.0, "previous_amount": 1100.0,
                        "increase_pct": 36.3, "date": "2026-11-05"}]}


@pytest.mark.parametrize(
    "text",
    ["You spent PKR 373,553 in 2026-11.", "Netflix rose 36.3% to PKR 1,499.00 on 2026-11-05.",
     "Spending was about 373.6k.", "- Savings rate 4.4%", "1. Income was PKR 390,700."],
)
def test_validator_accepts_numbers_from_facts(text: str) -> None:
    assert insights.invalid_numbers(text, FACTS) == []


@pytest.mark.parametrize(
    ("text", "bad"),
    [("You spent PKR 400,000.", ["400,000"]),
     ("Netflix rose by PKR 399.", ["399"]),  # a difference the facts do not contain
     ("Spending was 373,553.5 and 12%.", ["373,553.5", "12"])],
)
def test_validator_rejects_invented_numbers(text: str, bad: list[str]) -> None:
    assert insights.invalid_numbers(text, FACTS) == bad


ATTR_FACTS = {"month": "2026-11", "spending": 373553.0, "spending_change_pct": 6.1,
              "by_category": [{"category": "Entertainment", "total": 22795.0, "change_pct": 200.7},
                              {"category": "Dining", "total": 30100.0, "change_pct": -3.2}],
              "anomalies": [{"merchant": "NETFLIX.COM", "amount": 1499.0, "date": "2026-11-05"}]}


@pytest.mark.parametrize(
    "text",
    ["You spent PKR373,553 this month.",                       # currency glued to the number
     "Spending rose 6.1% overall.",
     "Spending rose 6.1%, driven by Entertainment.",          # global number before the entity
     "Entertainment reached PKR 22,795, up 200.7%.",
     "Entertainment spending surged 200.7% to PKR 22,795.",
     "Charges include PKR 30,100 for Dining and PKR 1,499 for Netflix.",  # name after the number
     "Entertainment surged while total spending rose 6.1%.",   # a month-level word makes it global
     "Netflix charged PKR 1,499 on 5 November 2026.",
     "Netflix charged PKR 1,499 on November 5th.",
     "Netflix charged PKR 1,499 on 2026-11-05.",
     "In November 2026 you spent PKR 373,553."],
)
def test_validator_accepts_correct_attribution_and_dates(text: str) -> None:
    assert insights.invalid_numbers(text, ATTR_FACTS) == []


@pytest.mark.parametrize(
    ("text", "bad"),
    [("Netflix rose x5.5.", ["5.5"]),                                   # B1: multiplier glued to x
     ("You made 5 trips to Netflix.", ["5"]),                           # B2: 5 only exists as a day
     ("Netflix charged you on 9 November.", ["9 November"]),            # B2: date not in the facts
     ("Dining was three times Netflix.", ["three"]),                    # B2: number words
     ("Entertainment spending doubled.", ["doubled"]),
     ("Entertainment surged to PKR 22,795 (6.1%).", ["6.1% (not entertainment's)"]),  # B3
     ("Dining reached PKR 22,795.", ["22,795 (not dining's)"]),
     ("Dining spending increased by 6.1%.", ["6.1% (not dining's)"])],  # seen in a live report
)
def test_validator_rejects_glued_word_date_and_misattributed_numbers(text: str, bad: list[str]) -> None:
    assert insights.invalid_numbers(text, ATTR_FACTS) == bad


def test_generate_checked_retries_once_naming_bad_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    replies = iter(["Spent PKR 999.", "Spent PKR 373,553."])

    def fake(prompt: str, model: str, purpose: str = "other") -> str:
        prompts.append(prompt)
        return next(replies)

    monkeypatch.setattr(llm, "complete", fake)
    text, bad = insights.generate_checked("P {x}{retry_note}", {"x": 1}, FACTS, "m")
    assert text == "Spent PKR 373,553." and bad == []
    assert "999" in prompts[1] and "NOT in the facts" in prompts[1]


def test_generate_checked_gives_up_after_one_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(llm, "complete", lambda p, m, **_: calls.append(p) or "Spent PKR 999.")
    assert insights.generate_checked("{retry_note}", {}, FACTS, "m") == (None, ["999"])
    assert len(calls) == 2


def test_thinking_trace_is_removed() -> None:
    assert insights.clean_llm_text("<think>2+2=5</think>\nHello") == "Hello"


@pytest.fixture
def facts() -> dict:
    load_sample_with_true_categories()
    with Session(get_engine()) as s:
        from app.services.anomalies import run_detectors
        run_detectors(s, default_user(), "2026-11")
        return build_facts(s, default_user(), "2026-11")


def test_facts_are_correct_sums(facts: dict) -> None:
    with SAMPLE.open(encoding="utf-8") as f:
        nov = [r for r in csv.DictReader(f) if r["Date"].startswith("2026-11")]
    debit = round(sum(float(r["Debit"] or 0) for r in nov), 2)
    credit = round(sum(float(r["Credit"] or 0) for r in nov), 2)
    assert facts["spending"] == debit and facts["income"] == credit
    assert facts["net"] == round(credit - debit, 2)
    assert round(sum(c["total"] for c in facts["by_category"]), 2) == debit
    assert facts["transactions"] == len(nov)
    assert len(facts["top_merchants"]) == 5
    assert {a["type"] for a in facts["anomalies"]} == {
        "duplicate_charge", "subscription_price_hike", "new_merchant_large", "amount_outlier", "category_surge"}
    ent = next(c for c in facts["by_category"] if c["category"] == "Entertainment")
    assert ent["change_pct"] > 100
    recurring = {r["merchant"] for r in facts["recurring"]["items"]}
    assert {"NETFLIX.COM", "SPOTIFY", "STANDING ORDER RENT FLAT", "LESCO ELECTRICITY BILL"} <= recurring
    assert "CAREEM RIDE" not in recurring and "IMTIAZ SUPER MARKET" not in recurring


def test_template_report_and_explanations_pass_their_own_validator(facts: dict) -> None:
    report = insights.template_report(facts)
    assert insights.invalid_numbers(report, facts) == []
    for section in ("## Summary", "## Observations", "## Unusual activity", "## Suggestions"):
        assert section in report
    for a in facts["anomalies"]:
        line = insights.template_explanation(a, facts["currency"])
        assert insights.invalid_numbers(line, a) == [], line


def test_insight_uses_insights_model_and_stores_it(monkeypatch: pytest.MonkeyPatch) -> None:
    load_sample_with_true_categories()
    monkeypatch.setenv("LLM_MODEL_INSIGHTS", "big:30b")
    get_settings.cache_clear()
    models: list[str] = []

    def fake(prompt: str, model: str, purpose: str = "other") -> str:
        models.append(model)
        if "ONE plain sentence" in prompt:
            return "This charge is unusual for you."
        return "## Summary\nYou spent PKR 373,553 in 2026-11."

    monkeypatch.setattr(llm, "complete", fake)
    with Session(get_engine()) as s:
        ins = insights.generate_insight(s, default_user(), "2026-11")
        assert (ins.validated, ins.model, ins.status.value) == (True, "big:30b", "done")
        assert set(models) == {"big:30b"}
        expl = s.exec(select(Anomaly)).all()
        assert len(expl) == 5 and all(a.model == "big:30b" for a in expl)
        assert json.loads(ins.facts_json)["spending"] == 373553.0


def test_insight_falls_back_to_template_when_llm_invents(monkeypatch: pytest.MonkeyPatch) -> None:
    load_sample_with_true_categories()
    monkeypatch.setattr(llm, "complete", lambda p, m, **_: "You saved PKR 123,456,789!")
    with Session(get_engine()) as s:
        ins = insights.generate_insight(s, default_user(), "2026-11")
        assert ins.validated is False and ins.model is None
        assert ins.rejected_for == "123,456,789"
        assert ins.narrative.startswith("## Summary")
        anomalies = s.exec(select(Anomaly)).all()
        assert all(a.model is None and a.explanation for a in anomalies)  # template explanations


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    async def ok(settings, client=None):  # noqa: ANN001, ANN202
        from app.schemas import ProviderHealth
        return ProviderHealth(provider="ollama", base_url="x", reachable=True, required_models=[], missing_models=[])

    monkeypatch.setattr("app.main.check_provider", ok)
    from app.main import app
    return logged_in(TestClient(app))


def test_insights_api(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "complete", lambda p, m, **_: "## Summary\nSpending was PKR 373,553.")
    with client:
        assert client.get("/insights/2026-11").status_code == 404
        load_sample_with_true_categories()
        r = client.post("/insights/2026-11")
        assert r.status_code == 202 and r.json()["status"] == "running"
        got = client.get("/insights/2026-11").json()  # background task already ran in TestClient
        assert got["status"] == "done" and got["validated"] is True
        assert got["facts"]["spending"] == 373553.0
        assert client.post("/insights/2026-11", params={"sync": True}).json()["status"] == "done"
        bell = client.get("/notifications").json()
        assert bell["unread"] == 2 and bell["items"][0]["kind"] == "report_ready"
        assert bell["items"][0]["title"] == "Your report for November 2026 is ready"
        assert bell["items"][0]["link"] == "/reports?months=2026-11"

        stats = client.get("/stats/summary").json()
        assert stats["months"] == ["2026-09", "2026-10", "2026-11"] and stats["month"] == "2026-11"
        assert stats["totals"]["spending"] == 373553.0
        assert [t["month"] for t in stats["trend"]] == stats["months"]
        assert client.get("/stats/summary", params={"month": "2026-10"}).json()["month"] == "2026-10"


def test_insights_api_records_failure(client: TestClient) -> None:
    with client:
        client.post("/insights/2026-05")
        got = client.get("/insights/2026-05").json()
        assert got["status"] == "failed" and "no transactions" in got["error"]
        [note] = client.get("/notifications").json()["items"]
        assert note["kind"] == "report_failed" and "no transactions" in note["body"]


def test_period_names() -> None:
    from app.services.facts import period_name
    assert period_name(["2026-11"]) == "November 2026"
    assert period_name(["2026-10", "2026-11"]) == "October and November 2026"
    assert period_name(["2026-09", "2026-10", "2026-11"]) == "September to November 2026"
    assert period_name(["2026-07", "2026-09", "2026-11"]) == "July, September and November 2026"
    assert period_name(["2025-11", "2025-12", "2026-01"]) == "November 2025 to January 2026"
    assert period_name(["2025-12", "2026-01"]) == "December 2025 and January 2026"


def test_single_month_report_names_the_month(facts: dict) -> None:
    assert facts["period"] == "November 2026" and facts["previous_month_name"] == "October 2026"
    report = insights.template_report(facts)
    assert "In November 2026 you received" in report and "this month" not in report


def test_multi_month_facts_combine_and_break_down() -> None:
    load_sample_with_true_categories()
    with Session(get_engine()) as s:
        oct_, nov = build_facts(s, default_user(), "2026-10"), build_facts(s, default_user(), "2026-11")
        both = build_facts(s, default_user(), ["2026-11", "2026-10"])  # order does not matter
    assert both["period"] == "October and November 2026" and both["months"] == ["2026-10", "2026-11"]
    assert both["spending"] == round(oct_["spending"] + nov["spending"], 2)
    assert [(m["month_name"], m["spending"]) for m in both["by_month"]] == [
        ("October 2026", oct_["spending"]), ("November 2026", nov["spending"])]
    assert both["by_month"][1]["spending_change_pct"] == nov["spending_change_pct"]
    assert [m["change_compared_with"] for m in both["by_month"]] == ["September 2026", "October 2026"]
    assert insights.invalid_numbers("October 2026 spending changed vs September 2026.", both) == []
    assert insights.invalid_numbers("Compared with July 2026.", both) == ["July 2026"]  # not in the facts
    assert insights.fact_dates({"merchant": "JAZZ 2026"}) == set()  # not a month name
    assert "previous_month" not in both and "change_pct" not in both["by_category"][0]
    assert both["largest_category"] == both["by_category"][0]["category"]
    assert both["top_merchant"] == both["top_merchants"][0]["merchant"]
    report = insights.template_report(both)
    assert "October and November 2026" in report and "- October 2026: income" in report
    assert insights.invalid_numbers(report, both) == []


def test_insights_api_for_selected_months(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    monkeypatch.setattr(llm, "complete", lambda p, m, **_: prompts.append(p) or "## Summary\nAll good.")
    with client:
        load_sample_with_true_categories()
        latest = client.post("/insights", params={"sync": True}).json()  # none selected: latest two
        assert latest["month"] == "2026-10,2026-11" and latest["status"] == "done"
        assert latest["facts"]["period"] == "October and November 2026"
        assert 'covering October and November 2026' in prompts[-1] and "## Month by month" in prompts[-1]
        picked = client.post("/insights", params={"months": ["2026-11", "2026-09"], "sync": True}).json()
        assert picked["month"] == "2026-09,2026-11"
        assert client.get("/insights/2026-11,2026-09").json()["facts"]["period"] == "September and November 2026"
        assert client.post("/insights", params={"months": ["2026-13"]}).status_code == 422


@pytest.mark.parametrize(
    ("text", "bad"),
    [("Groceries were the largest category at PKR 151,205.", ["the top category is Rent"]),
     ("Rent was the largest category, ahead of Groceries.", []),
     ("Groceries were the second largest category.", []),
     ("The top merchant was METRO CASH & CARRY.", ["the top merchant is STANDING ORDER RENT FLAT"]),
     ("The top merchant was STANDING ORDER RENT FLAT.", []),
     ("Groceries rose the most this year.", []),  # no "category" claim
     ("Groceries are 19.8%, with IMTIAZ SUPER MARKET being a top merchant.", [])],  # "a top", not "the top"
)
def test_ranking_claims_are_checked(text: str, bad: list[str]) -> None:
    facts = {"by_category": [{"category": "Rent", "total": 170000.0}, {"category": "Groceries", "total": 151205.0}],
             "top_merchants": [{"merchant": "STANDING ORDER RENT FLAT", "total": 170000.0},
                               {"merchant": "METRO CASH & CARRY", "total": 44306.0}]}
    assert insights.wrong_rankings(text, facts) == bad
