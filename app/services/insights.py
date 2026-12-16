"""Monthly insights: facts -> LLM narrative -> number validator -> retry -> template fallback.

The LLM never sees transactions, only the facts JSON, and every number it writes must
be found in that JSON (allowing for rounding to the precision written). One retry names
the offending numbers; a second failure stores a deterministic template report instead.
Anomaly explanations follow the same rule, one sentence each.
"""

import json
import logging
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

from sqlmodel import Session, col, select

from app.config import Settings, get_settings
from app.models import Anomaly, Insight, JobStatus
from app.services import anomalies as anomaly_service
from app.services import llm
from app.services.facts import build_facts, month_name

logger = logging.getLogger("ledgermind.insights")

# A number with optional thousands separators, decimals and a k suffix. It may follow a letter
# ("PKR373,553", "x5.5") but never a digit, comma or dot, so it is always read whole.
NUMBER_RE = re.compile(r"(?<![\d.,])-?\d[\d,]*(?:\.\d+)?(?:\s?[kK]\b)?")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})(?:-(\d{2}))?$")

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"])}
_MONTH_ALT = "|".join(sorted({*_MONTHS, *(m[:3] for m in _MONTHS), "sept"}, key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)?"
_NAMED_MONTH = re.compile(rf"({_MONTH_ALT})\.?\s+(\d{{4}})", re.I)
# date expressions in prose; each is checked against the facts' dates and then removed
_TEXT_DATES = [
    ("iso", re.compile(r"(?<![\d-])(\d{4})-(\d{2})(?:-(\d{2}))?(?![\d-])")),
    ("dmy", re.compile(rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?({_MONTH_ALT})\.?(?:,?\s+(\d{{4}}))?\b", re.I)),
    ("mdy", re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}}){_ORD}\b(?:,?\s+(\d{{4}}))?", re.I)),
    ("my", re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{4}})\b", re.I)),
]
# numbers written as words are checked like digits ("one" is left out: "one-off", "one of")
_WORD_NUMBERS = {
    **{w: float(i) for i, w in enumerate(
        ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"], start=2)},
    "thirty": 30.0, "forty": 40.0, "fifty": 50.0, "sixty": 60.0, "seventy": 70.0, "eighty": 80.0, "ninety": 90.0,
    "hundred": 100.0, "thousand": 1000.0, "million": 1e6,
    "doubled": 2.0, "tripled": 3.0, "quadrupled": 4.0, "halved": 0.5,
}
_WORD_RE = re.compile(r"\b(" + "|".join(_WORD_NUMBERS) + r")\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
# words that make the whole month (not a category or merchant) the subject of a number
_GLOBAL_TERMS = re.compile(r"\b(spending|spent|spend|income|earned|savings|saved|net|overall|total|in all|"
                           r"recurring|transactions)\b", re.I)
_NAMED_AFTER = re.compile(r"[\s%)]*(?:for|at|from|to|on|in|by|with)\s+(?:the\s+)?", re.I)
_OWN_SPEND = re.compile(r"^\s+(spending|spend|expenses|costs)\b", re.I)
_ENTITY_KEYS = ("category", "merchant")


# --------------------------------------------------------------------------- validator


def fact_numbers(obj: Any) -> set[float]:
    """Every number in the facts. Dates and months add only their year; their days and months are
    checked as dates (see fact_dates), so a "7" is not valid just because some date has a 7th."""
    out: set[float] = set()
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        out.add(abs(float(obj)))
    elif isinstance(obj, str):
        m = _ISO_DATE.match(obj)
        if m:
            out.add(float(m.group(1)))
        else:
            out |= {abs(float(x)) for x in re.findall(r"\d+(?:\.\d+)?", obj)}
    elif isinstance(obj, dict):
        for v in obj.values():
            out |= fact_numbers(v)
    elif isinstance(obj, Iterable):
        for v in obj:
            out |= fact_numbers(v)
    return out


def fact_dates(obj: Any) -> set[tuple[int, int, int | None]]:
    """(year, month, day or None) for every ISO date, ISO month or "July 2026" string in the facts."""
    out: set[tuple[int, int, int | None]] = set()
    if isinstance(obj, str):
        named = _NAMED_MONTH.fullmatch(obj.strip())  # "July 2026" (month names in the facts)
        if named:
            out.add((int(named.group(2)), _MONTHS_BY_PREFIX(named.group(1)), None))
        m = _ISO_DATE.match(obj)
        if m:
            y, mo, d = int(m.group(1)), int(m.group(2)), m.group(3)
            out.add((y, mo, None))
            if d:
                out.add((y, mo, int(d)))
    elif isinstance(obj, dict):
        for v in obj.values():
            out |= fact_dates(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= fact_dates(v)
    return out


def _date_ok(year: int | None, month: int, day: int | None, dates: set[tuple[int, int, int | None]]) -> bool:
    return any(mo == month and (day is None or d == day) and (year is None or y == year)
               for y, mo, d in dates if day is None or d is not None)


def _check_dates(text: str, dates: set[tuple[int, int, int | None]]) -> tuple[str, list[str]]:
    """Validate date expressions against the facts; returns the text with them blanked and the bad ones."""
    bad: list[str] = []
    for kind, rx in _TEXT_DATES:
        def check(m: re.Match[str], kind: str = kind) -> str:
            g = m.groups()
            if kind == "iso":
                y, mo, d = int(g[0]), int(g[1]), int(g[2]) if g[2] else None
            elif kind == "dmy":
                y, mo, d = (int(g[2]) if g[2] else None), _MONTHS_BY_PREFIX(g[1]), int(g[0])
            elif kind == "mdy":
                y, mo, d = (int(g[2]) if g[2] else None), _MONTHS_BY_PREFIX(g[0]), int(g[1])
            else:
                y, mo, d = int(g[1]), _MONTHS_BY_PREFIX(g[0]), None
            if not _date_ok(y, mo, d, dates):
                bad.append(m.group().strip())
            return " " * len(m.group())
        text = rx.sub(check, text)
    return text, bad


def _MONTHS_BY_PREFIX(name: str) -> int:  # noqa: N802 - reads like the table it wraps
    key = name.lower().rstrip(".")
    return next(v for k, v in _MONTHS.items() if k.startswith(key[:3]))


def _matches(token: str, allowed: set[float]) -> bool:
    text = token.replace(",", "").replace(" ", "").lstrip("-")
    scale = 1.0
    if text[-1] in "kK":
        text, scale = text[:-1], 1000.0
    decimals = len(text.split(".")[1]) if "." in text else 0
    shown = float(text)
    return any(round(v / scale, decimals) == shown for v in allowed)


def _value(token: str) -> float:
    text = token.replace(",", "").replace(" ", "").lstrip("-")
    if text[-1] in "kK":
        return float(text[:-1]) * 1000
    return float(text)


def number_owners(obj: Any, owner: frozenset[str] = frozenset()) -> list[tuple[float, frozenset[str]]]:
    """(value, entities) for every number in the facts; entities are the category/merchant names of the
    object the number sits in (empty for month-level numbers such as total spending)."""
    out: list[tuple[float, frozenset[str]]] = []
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return out
    if isinstance(obj, (int, float)):
        return [(abs(float(obj)), owner)]
    if isinstance(obj, dict):
        names = frozenset(str(obj[k]).lower() for k in _ENTITY_KEYS if isinstance(obj.get(k), str))
        here = names or owner
        for v in obj.values():
            out += number_owners(v, here)
    elif isinstance(obj, Iterable):
        for v in obj:
            out += number_owners(v, owner)
    return out


def _aliases(facts: dict[str, Any]) -> dict[str, str]:
    """Lower-case text a report may use for an entity -> the entity (merchants also by first word)."""
    names = {e for _, owners in number_owners(facts) for e in owners}
    out: dict[str, str] = {}
    for n in names:
        out[n] = n
        first = re.split(r"[^a-z0-9&]+", n)[0]
        if len(first) >= 4:
            out.setdefault(first, n)
    return out


def _decimals(token: str) -> int:
    text = token.replace(",", "").rstrip("kK ")
    return len(text.split(".")[1]) if "." in text else 0


def misattributed_numbers(text: str, facts: dict[str, Any]) -> list[str]:
    """Numbers that exist in the facts but are given to the wrong category or merchant.

    Expects text with list markers and dates already removed (as invalid_numbers does).

    The subject of a number is the closest category/merchant named before it in the same sentence,
    unless a month-level word ("spending", "income", ...) sits in between. A percentage must belong to
    its subject; an amount that belongs only to other categories or merchants is wrong too.
    """
    owners = number_owners(facts)
    aliases = _aliases(facts)
    if not aliases:
        return []
    alias_re = re.compile(r"\b(" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + r")\b",
                          re.I)
    bad: list[str] = []
    for sentence in _SENTENCE.split(text):
        found = list(alias_re.finditer(sentence))
        mentions = [(x.end(), aliases[x.group().lower()]) for x in found]
        for m in NUMBER_RE.finditer(sentence):
            before = [(end, ent) for end, ent in mentions if end <= m.start()]
            # "PKR 1,499 for Netflix": a name right after the number is its subject too
            after = [aliases[x.group().lower()] for x in found
                     if x.start() >= m.end() and _NAMED_AFTER.fullmatch(sentence[m.end():x.start()])][:1]
            if not before and not after:
                continue
            subjects = set(after)
            if before:
                end, subject = before[-1]
                # "Dining spending rose 6.1%": a spend word right after the name still means that category
                between = _OWN_SPEND.sub("", sentence[end:m.start()], count=1)
                if _GLOBAL_TERMS.search(between) and not after:
                    continue
                if not _GLOBAL_TERMS.search(between):
                    subjects.add(subject)
            token = m.group().strip()
            is_pct = sentence[m.end():m.end() + 2].lstrip().startswith("%")
            shown, places = _value(token), _decimals(token)
            holders = [o for v, o in owners if round(v, places) == round(shown, places)]
            if not holders:
                continue  # an invented number: invalid_numbers reports it
            if any(subj in o for subj in subjects for o in holders):
                continue
            if is_pct or all(o for o in holders):
                bad.append(f"{token}{'%' if is_pct else ''} (not {' or '.join(sorted(subjects))}'s)")
    return list(dict.fromkeys(bad))


_SUPERLATIVE = re.compile(r"\bthe\s+(?:single\s+)?(largest|biggest|highest|top|most)\b", re.I)  # not "a top merchant"
_NOT_FIRST = re.compile(r"\b(second|third|fourth|fifth|next|runner|another)\b", re.I)


def wrong_rankings(text: str, facts: dict[str, Any]) -> list[str]:
    """Sentences calling something the largest category or top merchant when the facts rank another first."""
    tops = [("categor", (facts.get("by_category") or [{}])[0].get("category")),
            ("merchant", (facts.get("top_merchants") or [{}])[0].get("merchant"))]
    bad = []
    for sentence in _SENTENCE.split(text):
        if not _SUPERLATIVE.search(sentence) or _NOT_FIRST.search(sentence):
            continue
        for word, top in tops:
            if not top or word not in sentence.lower():
                continue
            names = {top.lower(), *(a for a, ent in _aliases(facts).items() if ent == top.lower())}
            if not any(re.search(rf"\b{re.escape(n)}\b", sentence, re.I) for n in names):
                bad.append(f"the top {'category' if word == 'categor' else word} is {top}")
    return list(dict.fromkeys(bad))


def invalid_numbers(text: str, facts: dict[str, Any]) -> list[str]:
    """Numbers in `text` that are not in the facts (after rounding to the shown precision), dates that
    are not in the facts, numbers written as words, and real numbers attributed to the wrong entity."""
    allowed = fact_numbers(facts)
    body = _LIST_MARKER.sub("", text)
    body, bad = _check_dates(body, fact_dates(facts))
    bad += [m.group().strip() for m in NUMBER_RE.finditer(body) if not _matches(m.group().strip(), allowed)]
    bad += [m.group() for m in _WORD_RE.finditer(body) if _WORD_NUMBERS[m.group().lower()] not in allowed]
    bad += misattributed_numbers(body, facts)
    bad += wrong_rankings(body, facts)
    return list(dict.fromkeys(bad))


def clean_llm_text(text: str) -> str:
    """Drop any reasoning trace a hybrid model may emit."""
    return _THINK.sub("", text).strip()


# --------------------------------------------------------------------------- generation with guard


def generate_checked(prompt_template: str, variables: dict[str, Any], facts: dict[str, Any],
                     model: str, purpose: str = "report") -> tuple[str | None, list[str]]:
    """Generate, validate, retry once naming bad numbers. Returns (text or None, last bad numbers)."""
    note = ""
    bad: list[str] = []
    for _ in range(2):
        text = clean_llm_text(llm.complete(prompt_template.format(**variables, retry_note=note), model, purpose=purpose))
        bad = invalid_numbers(text, facts)
        if text and not bad:
            return text, []
        note = (f"\nYour previous answer used numbers or dates that are NOT in the facts, gave a number to the "
                f"wrong category or merchant, or ranked something wrongly: {', '.join(bad) or 'none'}. Rewrite it "
                "using only numbers and dates copied from the facts, each next to the item it belongs to.\n")
    return None, bad


# --------------------------------------------------------------------------- templates


def _fmt(x: float | None, currency: str = "") -> str:
    if x is None:
        return "n/a"
    s = f"{x:,.2f}".rstrip("0").rstrip(".")
    return f"{currency} {s}".strip()


def template_explanation(a: dict[str, Any], currency: str) -> str:
    """Deterministic one-liner for an anomaly (fallback, and the rule text the UI shows)."""
    t = a["type"]
    if t == "amount_outlier":
        return (f"{a['merchant']} charged {_fmt(a['amount'], currency)} on {a['date']}, far above your usual "
                f"{a['category']} spend of {_fmt(a['category_median'], currency)} (robust z {a['robust_z']}).")
    if t == "duplicate_charge":
        return (f"{a['merchant']} charged {_fmt(a['amount'], currency)} on {a['first_charge_date']} and again "
                f"on {a['date']}, {a['hours_apart']} hours apart: possibly a double charge.")
    if t == "subscription_price_hike":
        return (f"{a['merchant']} went from {_fmt(a['previous_amount'], currency)} to "
                f"{_fmt(a['amount'], currency)} (+{a['increase_pct']}%).")
    if t == "new_merchant_large":
        return (f"First payment to {a['merchant']}: {_fmt(a['amount'], currency)} on {a['date']}, above "
                f"{_fmt(a['category_percentile_amount'], currency)}, the {_fmt(a['category_percentile'])}th "
                f"percentile for {a['category']}.")
    if t == "category_surge":
        return (f"{a['category']} spending reached {_fmt(a['month_total'], currency)}, {a['ratio']}x the "
                f"recent average of {_fmt(a['trailing_average'], currency)}.")
    return f"{t}: {json.dumps(a)}"


def template_report(facts: dict[str, Any]) -> str:
    """A complete report built only from the facts (used when the LLM fails validation)."""
    c = facts["currency"]
    cats = facts["by_category"]
    lines = ["## Summary",
             f"In {facts['period']} you received {_fmt(facts['income'], c)} of income and spent "
             f"{_fmt(facts['spending'], c)}, leaving {_fmt(facts['net'], c)}. "
             f"Your savings rate was {_fmt(facts['savings_rate_pct'])}%.", "", "## Observations"]
    if cats:
        top = cats[0]
        lines.append(f"- {top['category']} was the largest category at {_fmt(top['total'], c)} "
                     f"({_fmt(top['share_pct'])}% of spending).")
    if facts.get("spending_change_pct") is not None:
        lines.append(f"- Spending changed {_fmt(facts['spending_change_pct'])}% from "
                     f"{_fmt(facts['previous_month_spending'], c)} in {facts['previous_month_name']}.")
    for m in facts.get("by_month", []):
        lines.append(f"- {m['month_name']}: income {_fmt(m['income'], c)}, spending {_fmt(m['spending'], c)}, "
                     f"net {_fmt(m['net'], c)}.")
    movers = [x for x in cats if x.get("change_pct") is not None]
    if movers:
        m = max(movers, key=lambda x: abs(x["change_pct"]))
        lines.append(f"- {m['category']} moved the most: {_fmt(m['change_pct'])}% vs last month.")
    if facts["top_merchants"]:
        t = facts["top_merchants"][0]
        lines.append(f"- Top merchant: {t['merchant']} with {_fmt(t['total'], c)} over {t['transactions']} transactions.")
    rec = facts["recurring"]
    lines.append(f"- {rec['count']} recurring charges cost {_fmt(rec['monthly_total'], c)} in "
                 f"{month_name(facts['months'][-1])}.")
    lines += ["", "## Unusual activity"]
    lines += [f"- {template_explanation(a, c)}" for a in facts["anomalies"]] or [f"Nothing unusual in {facts['period']}."]
    lines += ["", "## Suggestions",
              "- Review the flagged items above and dismiss the ones you expected.",
              "- Check your recurring charges and cancel any you no longer use."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- anomalies


def explain_anomalies(session: Session, user_id: int, month: str, currency: str, model: str) -> int:
    """Write a validated one-line explanation for each of the user's anomalies that has none."""
    rows = session.exec(select(Anomaly).where(Anomaly.user_id == user_id, Anomaly.month == month,
                                              col(Anomaly.explanation).is_(None))).all()
    prompt = llm.load_prompt("explain_anomaly")
    for a in rows:
        details = {"type": a.type, **json.loads(a.details_json)}
        text, _ = generate_checked(prompt, {"month": month, "type": a.type, "currency": currency,
                                            "facts": json.dumps(details, indent=1)}, details, model, purpose="explain")
        if text:
            a.explanation, a.model = text.splitlines()[0].strip(), model
        else:
            a.explanation, a.model = template_explanation(details, currency), None
        session.add(a)
    session.commit()
    return len(rows)


# --------------------------------------------------------------------------- report


def get_insight(session: Session, user_id: int, period: str) -> Insight | None:
    """The user's stored report for a period key."""
    return session.exec(select(Insight).where(Insight.user_id == user_id, Insight.month == period)).first()


def _get_or_create(session: Session, user_id: int, month: str) -> Insight:
    return get_insight(session, user_id, month) or Insight(user_id=user_id, month=month, facts_json="{}",
                                                           narrative="")


def mark_running(session: Session, user_id: int, month: str) -> Insight:
    """Create or reset the user's report row for this period to `running`."""
    ins = _get_or_create(session, user_id, month)
    ins.status, ins.error = JobStatus.running, None
    session.add(ins)
    session.commit()
    session.refresh(ins)
    return ins


def period_key(months: Iterable[str]) -> str:
    """Months -> the key a report is stored under: '2026-11' or '2026-10,2026-11'."""
    return ",".join(sorted(set(months)))


def generate_insight(session: Session, user_id: int, period: str, s: Settings | None = None) -> Insight:
    """Build facts for the period ('2026-11' or '2026-10,2026-11'), explain anomalies, write and
    validate the narrative, store everything under the period key."""
    s = s or get_settings()
    model = s.insights_model
    months = period.split(",")
    for m in months:
        # always re-detect so the report reflects the current data; unchanged flags keep their explanations
        anomaly_service.run_detectors(session, user_id, m, s)
    facts = build_facts(session, user_id, months, s)
    for m in months:
        explain_anomalies(session, user_id, m, facts["currency"], model)
    facts = build_facts(session, user_id, months, s)
    month = period

    variables = {"period": facts["period"], "currency": facts["currency"], "facts": json.dumps(facts, indent=1)}
    narrative, bad = generate_checked(llm.load_prompt("insights"), variables, facts, model)
    ins = _get_or_create(session, user_id, month)
    if narrative:
        ins.narrative, ins.validated, ins.model, ins.rejected_for = narrative, True, model, None
    else:
        logger.warning("insights for %s failed validation twice (bad numbers: %s); using template", month, bad)
        ins.narrative, ins.validated, ins.model = template_report(facts), False, None
        ins.rejected_for = "; ".join(bad)
    ins.facts_json = json.dumps(facts)
    ins.status, ins.error, ins.created_at = JobStatus.done, None, datetime.now(timezone.utc)
    session.add(ins)
    session.commit()
    session.refresh(ins)
    return ins
