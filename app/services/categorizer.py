"""Categorization cascade: rules/cache -> RAG kNN vote -> batched LLM -> review queue.

Work is done per unique `merchant_clean`, so a merchant that repeats in an import is
decided once. The first row of a merchant records the stage that decided it; later
rows of the same merchant in the same run are cache hits (`source=rule`).
"""

import logging
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import httpx
from sqlmodel import Session, col, or_, select

from app.config import Settings, get_settings
from app.models import Correction, Rule, Source, Transaction
from app.schemas import CategorizationBatch, CategorizedItem
from app.services import llm, vectorstore
from app.services.vectorstore import Neighbour
from app.taxonomy import CATEGORIES, FALLBACK_CATEGORY

logger = logging.getLogger("ledgermind.categorizer")
ProgressFn = Callable[[int, int], None]
_CANONICAL = {c.lower(): c for c in CATEGORIES}


@dataclass(frozen=True)
class Pending:
    """A unique merchant waiting for a category."""

    merchant: str
    raw_description: str
    amount: float


@dataclass(frozen=True)
class Decision:
    """The cascade's answer for one merchant."""

    category: str
    confidence: float
    source: Source
    needs_review: bool
    model: str | None
    reason: str = ""


# --------------------------------------------------------------------------- stage 1: rules and cache


def match_rule(rules: Sequence[Rule], merchant: str) -> Rule | None:
    """First rule (highest priority first) whose regex matches the merchant, case-insensitive."""
    for rule in rules:
        try:
            if re.search(rule.pattern, merchant, flags=re.IGNORECASE):
                return rule
        except re.error:
            logger.warning("skipping invalid rule %s: %r", rule.id, rule.pattern)
    return None


def as_cache_hit(d: Decision) -> Decision:
    """A repeat of an already-decided merchant: source=rule, confidence 1.0 (spec), original model kept."""
    return replace(d, source=Source.rule, confidence=1.0, reason="cache")


def rule_or_cache(item: Pending, rules: Sequence[Rule], cache: dict[str, Decision]) -> Decision | None:
    """Regex rule or an earlier confident decision for the identical merchant."""
    rule = match_rule(rules, item.merchant)
    if rule:
        return Decision(rule.category, 1.0, Source.rule, False, None, f"rule {rule.pattern}")
    hit = cache.get(item.merchant)
    if hit and not hit.needs_review:
        return as_cache_hit(hit)
    return None


# --------------------------------------------------------------------------- stage 2: RAG vote


def rag_vote(neighbours: Sequence[Neighbour], s: Settings) -> Decision | None:
    """Accept when the top match is very similar and enough neighbours agree with it.

    The agreeing category must be the top match's own category: four loosely similar
    neighbours must not outvote an exact match (they send the row to the LLM instead).
    """
    if not neighbours or neighbours[0].similarity < s.rag_sim_threshold:
        return None
    category = neighbours[0].category
    votes = sum(n.category == category for n in neighbours)
    if votes < s.rag_min_agree or category not in CATEGORIES:
        return None
    confidence = round(votes / len(neighbours) * neighbours[0].similarity, 3)
    return Decision(category, confidence, Source.rag, False, s.embed_model,
                    f"{votes}/{len(neighbours)} neighbours, top sim {neighbours[0].similarity:.2f}")


# --------------------------------------------------------------------------- stage 3: LLM


def _format_item(idx: int, item: Pending, neighbours: Sequence[Neighbour]) -> str:
    direction = "money in" if item.amount > 0 else "money out"
    examples = "; ".join(f'"{n.text}" -> {n.category} ({n.similarity:.2f})' for n in neighbours) or "none"
    return (f'- id={idx} | merchant="{item.merchant}" | raw="{item.raw_description}" | '
            f"{direction} {abs(item.amount):.2f}\n  similar examples: {examples}")


def _ask_llm(items: list[tuple[int, Pending]], neighbours: dict[str, list[Neighbour]],
             model: str, retry_note: str) -> tuple[dict[int, CategorizedItem], str]:
    """One structured call. Returns the valid items by id and an error note for the rest."""
    prompt_items = "\n".join(_format_item(i, p, neighbours.get(p.merchant, [])) for i, p in items)
    try:
        out = llm.structured_predict(
            CategorizationBatch, llm.load_prompt("categorize"), model,
            categories=", ".join(CATEGORIES), transactions=prompt_items, retry_note=retry_note,
        )
    except (ValueError, httpx.TimeoutException) as exc:
        return {}, f"the previous answer was not valid JSON for the schema ({type(exc).__name__})"
    sent = {i: p.merchant for i, p in items}
    valid: dict[int, CategorizedItem] = {}
    bad: list[str] = []
    for it in out.items:
        if it.id not in sent or it.id in valid:
            continue
        canon = _CANONICAL.get(it.category.strip().lower())
        if it.merchant_clean.strip().upper() != sent[it.id].upper():
            bad.append(f"id={it.id} answered for merchant {it.merchant_clean!r}, expected {sent[it.id]!r}")
        elif canon:
            valid[it.id] = it.model_copy(update={"category": canon})
        else:
            bad.append(f"id={it.id} used unknown category {it.category!r}")
    named = {int(b[3:].split()[0]) for b in bad}
    bad += [f"id={i} was missing" for i in sorted(sent.keys() - valid.keys() - named)]
    return valid, "; ".join(bad)


def llm_batch(batch: list[Pending], neighbours: dict[str, list[Neighbour]], s: Settings,
              model: str) -> dict[str, Decision]:
    """Categorize one batch; invalid answers get one retry, then Other + needs_review."""
    items = list(enumerate(batch))
    valid, error = _ask_llm(items, neighbours, model, "")
    failed = [(i, p) for i, p in items if i not in valid]
    if failed:
        note = f"\nIMPORTANT: {error}. Use only the allowed category names and answer every id.\n"
        retry_valid, _ = _ask_llm(failed, neighbours, model, note)
        valid.update(retry_valid)
    out: dict[str, Decision] = {}
    for i, p in items:
        it = valid.get(i)
        if it is None:
            out[p.merchant] = Decision(FALLBACK_CATEGORY, 0.0, Source.llm, True, model, "invalid LLM output")
        else:
            review = it.confidence < s.review_conf_threshold
            out[p.merchant] = Decision(it.category, round(it.confidence, 3), Source.llm, review, model, it.reason)
    return out


# --------------------------------------------------------------------------- cascade


def categorize_pending(
    items: Sequence[Pending], rules: Sequence[Rule], cache: dict[str, Decision],
    s: Settings | None = None, model: str | None = None, progress: ProgressFn | None = None,
    user_id: int | None = None,
) -> dict[str, Decision]:
    """Run the full cascade over unique merchants. Pure apart from model calls."""
    s = s or get_settings()
    model = model or s.llm_model
    unique = list({p.merchant: p for p in items}.values())
    total, done = len(unique), 0
    report = progress or (lambda d, t: None)

    decisions: dict[str, Decision] = {}
    for p in unique:
        d = rule_or_cache(p, rules, cache)
        if d:
            decisions[p.merchant] = d
    remaining = [p for p in unique if p.merchant not in decisions]
    done = total - len(remaining)
    report(done, total)

    neighbours = dict(zip([p.merchant for p in remaining],
                          vectorstore.query_many([p.merchant for p in remaining], s.rag_top_k, user_id)))
    for p in remaining:
        d = rag_vote(neighbours[p.merchant], s)
        if d:
            decisions[p.merchant] = d
    remaining = [p for p in remaining if p.merchant not in decisions]
    done = total - len(remaining)
    report(done, total)

    for start in range(0, len(remaining), s.llm_batch_size):
        batch = remaining[start : start + s.llm_batch_size]
        decisions.update(llm_batch(batch, neighbours, s, model))
        done += len(batch)
        report(done, total)
    return decisions


def load_rules(session: Session, user_id: int) -> list[Rule]:
    """Built-in rules plus the user's own, highest priority first."""
    return list(session.exec(select(Rule).where(or_(col(Rule.user_id).is_(None), Rule.user_id == user_id))
                             .order_by(col(Rule.priority).desc(), col(Rule.id))).all())


def load_cache(session: Session, user_id: int) -> dict[str, Decision]:
    """The user's confident earlier decisions per merchant; their corrections win over everything else."""
    rows = session.exec(
        select(Transaction).where(Transaction.user_id == user_id, col(Transaction.category).is_not(None),
                                  col(Transaction.needs_review).is_(False))
        .order_by(col(Transaction.id))
    ).all()
    cache: dict[str, Decision] = {}
    for t in rows:
        current = cache.get(t.merchant_clean)
        if current and current.source == Source.user and t.source != Source.user:
            continue
        cache[t.merchant_clean] = Decision(t.category or FALLBACK_CATEGORY, t.confidence or 1.0,
                                           t.source or Source.rule, False, t.model)
    return cache


def categorize_transactions(
    session: Session, txns: Sequence[Transaction], progress: ProgressFn | None = None,
    model: str | None = None,
) -> Counter[str]:
    """Categorize and save `txns` (all of one user); returns how many rows each source resolved."""
    if not txns:
        return Counter()
    from app.services.seeding import ensure_seeded  # local import: seeding imports ingest

    user_id = txns[0].user_id
    assert all(t.user_id == user_id for t in txns), "one user's transactions at a time"
    ensure_seeded()
    cache = load_cache(session, user_id)  # excludes needs_review rows, so re-runs do not self-confirm
    pending = [Pending(t.merchant_clean, t.raw_description, t.amount) for t in txns]
    decisions = categorize_pending(pending, load_rules(session, user_id), cache, model=model, progress=progress,
                                   user_id=user_id)
    stats: Counter[str] = Counter()
    first_seen: set[str] = set()
    for t in txns:
        d = decisions[t.merchant_clean]
        if t.merchant_clean in first_seen and not d.needs_review:
            d = as_cache_hit(d)
        first_seen.add(t.merchant_clean)
        t.category, t.confidence, t.source = d.category, d.confidence, d.source
        t.needs_review, t.model = d.needs_review, d.model
        session.add(t)
        stats[d.source.value] += 1
    session.commit()
    return stats


# --------------------------------------------------------------------------- corrections


def apply_correction(session: Session, txn: Transaction, category: str) -> tuple[Correction, bool]:
    """Set a user category, write the audit row and upsert the merchant into Chroma.

    Returns (correction, vector_updated). The DB change is kept even if the vector
    store is unreachable; `scripts/seed_vectors.py` re-embeds corrections later.
    """
    canon = _CANONICAL.get(category.strip().lower())
    if canon is None:
        raise ValueError(f"unknown category {category!r}; allowed: {', '.join(CATEGORIES)}")
    correction = Correction(transaction_id=txn.id, old_category=txn.category, new_category=canon)  # type: ignore[arg-type]
    txn.category, txn.confidence, txn.source, txn.needs_review, txn.model = canon, 1.0, Source.user, False, None
    session.add_all([correction, txn])
    session.commit()
    session.refresh(txn)
    try:
        vectorstore.upsert_correction(txn.merchant_clean, canon, txn.user_id)
        return correction, True
    except Exception:  # noqa: BLE001 - provider down must not lose the correction
        logger.exception("could not upsert correction for %r into Chroma", txn.merchant_clean)
        return correction, False
