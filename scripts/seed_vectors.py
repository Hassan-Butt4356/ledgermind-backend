"""Embed the labelled seed rows and all user corrections into Chroma.

Run again after changing EMBED_MODEL (a new collection is created automatically):

    uv run python -m scripts.seed_vectors            # train split + corrections
    uv run python -m scripts.seed_vectors --reset    # drop the collection first
"""

import argparse

from sqlmodel import Session, col, select

from app.config import get_settings
from app.db import get_engine, init_db
from app.models import Correction, Transaction
from app.services import vectorstore
from app.services.seeding import SEED_CSV, seed_examples

__all__ = ["SEED_CSV", "seed", "seed_examples"]


def latest_corrections(session: Session) -> dict[tuple[str, int], str]:
    """(merchant_clean, user_id) -> that user's most recent corrected category."""
    rows = session.exec(
        select(Transaction.merchant_clean, Transaction.user_id, Correction.new_category)
        .join(Transaction, col(Transaction.id) == Correction.transaction_id)
        .order_by(col(Correction.id))
    ).all()
    return {(merchant, user_id): category for merchant, user_id, category in rows}


def seed(reset: bool = False) -> tuple[int, int]:
    """Write seeds then corrections (corrections replace seeds with the same text)."""
    if reset:
        vectorstore.reset_collection()
    n_seed = vectorstore.add_examples(seed_examples())
    init_db()
    with Session(get_engine()) as session:
        corrections = latest_corrections(session)
    for (merchant, user_id), category in corrections.items():
        vectorstore.upsert_correction(merchant, category, user_id)
    return n_seed, len(corrections)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="drop the collection before seeding")
    args = parser.parse_args()
    s = get_settings()
    n_seed, n_corr = seed(args.reset)
    print(f"collection {s.chroma_collection}: {n_seed} seed examples, {n_corr} corrections, "
          f"{vectorstore.count()} vectors total (embed model {s.embed_model})")


if __name__ == "__main__":
    main()
