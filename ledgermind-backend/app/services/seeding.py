"""Labelled seed examples for the vector store, and first-run auto-seeding."""

import csv
import logging
from pathlib import Path

from app.services import vectorstore
from app.services.ingest import clean_merchant
from app.services.vectorstore import Example

logger = logging.getLogger("ledgermind.seeding")
SEED_CSV = Path(__file__).resolve().parents[2] / "data" / "seed_labelled.csv"


def seed_examples(path: Path = SEED_CSV, split: str = "train") -> list[Example]:
    """Rows of one split from the labelled CSV, as examples keyed on the cleaned merchant."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return [
        Example(clean_merchant(r["description"]), r["category"], "seed",
                vectorstore.example_id("seed", r["description"], r["category"]))
        for r in rows
    ]


def ensure_seeded() -> int:
    """Seed the current collection from the train split if it is empty (first run, or new EMBED_MODEL)."""
    if vectorstore.count() > 0 or not SEED_CSV.exists():
        return 0
    n = vectorstore.add_examples(seed_examples())
    logger.info("seeded %d labelled examples into %s", n, vectorstore.get_collection().name)
    return n
