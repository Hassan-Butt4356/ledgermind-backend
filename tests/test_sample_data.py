"""Sanity checks for the synthetic data in data/ (M2)."""

import csv
from collections import Counter
from pathlib import Path

import pytest

import scripts.generate_sample_data as gen
from app.config import Settings
from app.taxonomy import CATEGORIES

DATA = Path(__file__).resolve().parents[1] / "data"


def _read(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def truth() -> list[gen.Row]:
    return gen.build_statement(Settings())


def test_files_are_up_to_date_with_generator(truth: list[gen.Row]) -> None:
    """Committed CSVs equal a fresh deterministic run."""
    on_disk = [list(r.values()) for r in _read("sample_statement.csv")]
    assert on_disk == gen.statement_csv_rows(truth)
    assert [list(r.values()) for r in _read("seed_labelled.csv")] == gen.build_seed()


def test_history_file_is_reproducible_and_ends_at_the_statement_opening_balance() -> None:
    history = gen.build_history(Settings())
    opening = gen.OPENING_BALANCE - sum(r.amount for r in history)
    on_disk = [list(r.values()) for r in _read("sample_history.csv")]
    assert on_disk == gen.statement_csv_rows(history, opening)
    assert {r.month for r in history} == {"2026-05", "2026-06", "2026-07", "2026-08"}
    assert float(on_disk[-1][4]) == gen.OPENING_BALANCE


def test_statement_shape(truth: list[gen.Row]) -> None:
    rows = _read("sample_statement.csv")
    assert 280 <= len(rows) <= 320
    assert {r["Date"][:7] for r in rows} == {"2026-09", "2026-10", "2026-11"}
    for r in rows:
        assert bool(r["Debit"]) != bool(r["Credit"])  # exactly one side filled
        assert float(r["Balance"]) > 0
    assert {r.category for r in truth} == set(CATEGORIES)
    assert len({r["Description"] for r in rows}) == len(rows)  # noise makes every line unique


def test_seed_shape() -> None:
    rows = _read("seed_labelled.csv")
    assert len(rows) == 200
    split = Counter(r["split"] for r in rows)
    assert split == {"train": 150, "test": 50}
    for part in ("train", "test"):
        assert {r["category"] for r in rows if r["split"] == part} == set(CATEGORIES)
    assert all(r["category"] in CATEGORIES for r in rows)
    assert all((float(r["amount"]) > 0) == (r["category"] == "Income") for r in rows)
    novel = [r for r in rows if r["novel"] == "true"]
    assert len(novel) == 30 and all(r["split"] == "test" for r in novel)


def test_novel_test_merchants_never_appear_in_train() -> None:
    novel_cleans = {mer.clean for _, nov in gen.SEED_EXTRAS.values() for mer in nov}
    train = [r["description"] for r in _read("seed_labelled.csv") if r["split"] == "train"]
    assert not any(c in d for c in novel_cleans for d in train)


def test_november_flags_exactly_the_planted_anomalies(truth: list[gen.Row]) -> None:
    flags = gen.reference_flags(truth, Settings(), "2026-11")
    assert set(flags) == gen.EXPECTED_NOV


def test_october_and_september_are_clean(truth: list[gen.Row]) -> None:
    assert gen.reference_flags(truth, Settings(), "2026-10") == {}
    assert gen.reference_flags(truth, Settings(), "2026-09") == {}


def test_planted_md_lists_every_anomaly() -> None:
    text = (DATA / "PLANTED.md").read_text(encoding="utf-8")
    for detector, _ in gen.EXPECTED_NOV:
        assert f"`{detector}`" in text
    assert "NOT DETECTED" not in text
