"""Evaluate the categorization cascade on the 50 held-out rows of data/seed_labelled.csv.

Seeds an isolated Chroma store with the 150 training rows (so user corrections never
leak into the eval), runs rules -> RAG -> LLM on the test rows with an empty cache, and
reports accuracy (overall, known vs novel merchants), a confusion matrix, the share of
rows resolved by rule / rag / llm, the review share and seconds per 100 rows.

    uv run python -m scripts.eval_categorizer
    uv run python -m scripts.eval_categorizer --model qwen3:4b-instruct-2507-q4_K_M
    uv run python -m scripts.eval_categorizer --model qwen3:30b-a3b

Results are written to data/eval/results_<model>.json.
"""

import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import confusion_matrix

from app.config import get_settings
from app.models import Rule
from app.services import categorizer, llm, vectorstore
from app.services.categorizer import Pending
from app.services.ingest import clean_merchant
from app.taxonomy import CATEGORIES, DEFAULT_RULES
from scripts.seed_vectors import SEED_CSV, seed_examples

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"


def configure(model: str | None, chroma_dir: Path) -> None:
    """Point settings at the eval Chroma dir and the chosen model, then drop cached clients."""
    os.environ["CHROMA_DIR"] = str(chroma_dir)
    if model:
        os.environ["LLM_MODEL"] = model
    get_settings.cache_clear()
    llm.reset_clients()


def load_rows(split: str = "test") -> list[dict[str, str]]:
    """Labelled rows of one split."""
    with SEED_CSV.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def default_rules() -> list[Rule]:
    """The system rules, as unsaved Rule objects."""
    return [Rule(id=i, pattern=p, category=c, priority=pr) for i, (p, c, pr) in enumerate(DEFAULT_RULES)]


def warm_up(model: str) -> None:
    """Load the model into memory so its load time does not count as categorization time."""
    llm.complete("Reply with OK.", model)
    llm.embed_texts(["warm up"])


def evaluate(rows: list[dict[str, str]], model: str) -> dict[str, Any]:
    """Run the cascade on `rows` and compute the metrics."""
    s = get_settings()
    pending = [Pending(clean_merchant(r["description"]), r["description"], float(r["amount"])) for r in rows]
    start = time.perf_counter()
    decisions = categorizer.categorize_pending(pending, default_rules(), {}, s, model=model)
    elapsed = time.perf_counter() - start

    preds = [decisions[p.merchant] for p in pending]
    truth = [r["category"] for r in rows]
    correct = [d.category == t for d, t in zip(preds, truth)]
    novel = [r["novel"] == "true" for r in rows]
    sources = Counter(d.source.value for d in preds)
    n = len(rows)

    def acc(mask: list[bool]) -> float | None:
        picked = [c for c, m in zip(correct, mask) if m]
        return round(sum(picked) / len(picked), 4) if picked else None

    auto = [not d.needs_review for d in preds]
    cm = confusion_matrix(truth, [d.category for d in preds], labels=list(CATEGORIES))
    return {
        "model": model,
        "embed_model": s.embed_model,
        "rows": n,
        "accuracy": round(sum(correct) / n, 4),
        "accuracy_known_merchants": acc([not x for x in novel]),
        "accuracy_novel_merchants": acc(novel),
        "accuracy_auto_accepted": acc(auto),
        "share": {src: round(sources.get(src, 0) / n, 4) for src in ("rule", "rag", "llm")},
        "never_needed_llm": round(1 - sources.get("llm", 0) / n, 4),
        "needs_review_share": round(sum(d.needs_review for d in preds) / n, 4),
        "seconds_total": round(elapsed, 2),
        "seconds_per_100_rows": round(elapsed / n * 100, 2),
        "thresholds": {"rag_sim_threshold": s.rag_sim_threshold, "rag_min_agree": s.rag_min_agree,
                       "review_conf_threshold": s.review_conf_threshold, "llm_batch_size": s.llm_batch_size},
        "confusion_matrix": {"labels": list(CATEGORIES), "matrix": cm.tolist()},
        "errors": [
            {"description": r["description"], "merchant": p.merchant, "expected": r["category"],
             "predicted": d.category, "source": d.source.value, "confidence": d.confidence, "novel": r["novel"]}
            for r, p, d, ok in zip(rows, pending, preds, correct) if not ok
        ],
    }


def print_report(res: dict[str, Any]) -> None:
    """Human-readable summary, confusion matrix and errors."""
    print(f"\nModel {res['model']}  (embeddings {res['embed_model']}), {res['rows']} held-out rows")
    print(f"  accuracy            {res['accuracy']:.1%}")
    print(f"    known merchants   {res['accuracy_known_merchants']:.1%}")
    print(f"    novel merchants   {res['accuracy_novel_merchants']:.1%}")
    if res["accuracy_auto_accepted"] is not None:
        print(f"    auto-accepted     {res['accuracy_auto_accepted']:.1%}")
    sh = res["share"]
    print(f"  resolved by         rule {sh['rule']:.0%} | rag {sh['rag']:.0%} | llm {sh['llm']:.0%}")
    print(f"  needs review        {res['needs_review_share']:.0%}")
    print(f"  speed               {res['seconds_per_100_rows']:.1f} s per 100 rows ({res['seconds_total']:.1f} s total)")
    cm = res["confusion_matrix"]
    short = [c[:5] for c in cm["labels"]]
    df = pd.DataFrame(cm["matrix"], index=cm["labels"], columns=short)
    df = df.loc[(df.sum(axis=1) > 0) | (df.sum(axis=0) > 0).values]
    print("\nConfusion matrix (rows = truth, columns = predicted):")
    print(df.to_string())
    if res["errors"]:
        print("\nErrors:")
        for e in res["errors"]:
            print(f"  {e['merchant']!r}: expected {e['expected']}, got {e['predicted']} "
                  f"({e['source']}, conf {e['confidence']}, novel={e['novel']})")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="override LLM_MODEL for this run")
    parser.add_argument("--chroma-dir", type=Path, default=EVAL_DIR / "chroma", help="isolated eval vector store")
    parser.add_argument("--no-warmup", action="store_true", help="include model load time in the timing")
    args = parser.parse_args()

    configure(args.model, args.chroma_dir)
    s = get_settings()
    vectorstore.reset_collection()
    vectorstore.add_examples(seed_examples(split="train"))
    if not args.no_warmup:
        warm_up(s.llm_model)
    res = evaluate(load_rows("test"), s.llm_model)
    print_report(res)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"results_{s.llm_model.replace(':', '_').replace('/', '_')}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
