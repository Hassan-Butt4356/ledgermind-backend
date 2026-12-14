"""The fixed category taxonomy from the spec (data, not configuration)."""

INCOME_CATEGORIES: frozenset[str] = frozenset({"Income"})

CATEGORIES: tuple[str, ...] = (
    "Groceries",
    "Dining",
    "Transport",
    "Rent",
    "Utilities",
    "Subscriptions",
    "Shopping",
    "Health",
    "Education",
    "Travel",
    "Entertainment",
    "Transfers",
    "Income",
    "Fees",
    "Other",
)

FALLBACK_CATEGORY = "Other"

# Categories whose monthly charges count as recurring even when the amount varies (bills).
BILL_CATEGORIES: frozenset[str] = frozenset({"Rent", "Utilities", "Subscriptions", "Fees", "Education"})

# System rules seeded on first start: (regex on merchant_clean, category, priority).
# Kept deliberately small; users add their own through POST /rules.
DEFAULT_RULES: tuple[tuple[str, str, int], ...] = (
    (r"\bSALARY\b", "Income", 100),
    (r"\bRENT\b", "Rent", 90),
)
