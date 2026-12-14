"""M5: the eval script's metrics, with fake embeddings and a fake LLM."""

from pathlib import Path

import pytest

from app.services import llm, vectorstore
from scripts import eval_categorizer as ev
from scripts.seed_vectors import seed_examples
from tests.fakes import ScriptedLLM, fake_embed_texts


def test_evaluate_reports_all_metrics(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(vectorstore, "embed_texts", fake_embed_texts)
    monkeypatch.setenv("LLM_MODEL", "restored-after-test")  # configure() writes os.environ
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    ev.configure("fake:model", tmp_path / "chroma")
    vectorstore.add_examples(seed_examples(split="train"))
    fake = ScriptedLLM(lambda m: ("Other", 0.5))
    monkeypatch.setattr(llm, "structured_predict", fake)

    rows = ev.load_rows("test")
    assert len(rows) == 50
    res = ev.evaluate(rows, "fake:model")

    assert res["model"] == "fake:model" and set(fake.models) == {"fake:model"}
    assert res["rows"] == 50
    assert sum(res["share"].values()) == pytest.approx(1.0)
    assert res["share"]["rule"] > 0  # SALARY / RENT system rules
    assert sum(map(sum, res["confusion_matrix"]["matrix"])) == 50
    assert 0 <= res["accuracy_novel_merchants"] <= res["accuracy"] <= 1
    assert res["needs_review_share"] == res["share"]["llm"]  # every LLM answer had conf 0.5
    assert res["seconds_per_100_rows"] >= 0
    ev.print_report(res)
