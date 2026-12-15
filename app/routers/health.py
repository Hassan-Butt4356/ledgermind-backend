"""GET /health: app, database and model-provider status."""

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlmodel import Session

from app.config import Settings, get_settings
from app.db import get_session
from app.schemas import DBHealth, HealthResponse, ProviderHealth
from app.services.llm import check_provider

router = APIRouter(tags=["health"])


def check_db(session: Session) -> DBHealth:
    """Run `SELECT 1` against the database."""
    try:
        session.exec(text("SELECT 1"))  # type: ignore[call-overload]
        return DBHealth(ok=True)
    except Exception as exc:  # noqa: BLE001 - report any DB failure
        return DBHealth(ok=False, error=f"{type(exc).__name__}: {exc}")


def build_message(db: DBHealth, llm: ProviderHealth) -> str:
    """Human-readable summary naming exactly what is wrong."""
    problems: list[str] = []
    if not db.ok:
        problems.append(f"Database error: {db.error}")
    if not llm.reachable:
        problems.append(f"Cannot reach {llm.provider} at {llm.base_url}: {llm.error}")
    elif llm.missing_models:
        names = ", ".join(llm.missing_models)
        hint = (
            " Run: " + "; ".join(f"ollama pull {m}" for m in llm.missing_models)
            if llm.provider == "ollama"
            else ""
        )
        problems.append(f"Models in .env not available on {llm.provider}: {names}.{hint}")
    return " | ".join(problems) if problems else "All systems ok"


@router.get("/health", response_model=HealthResponse)
async def health(
    response: Response,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Return 200 when everything is ready, 503 with a clear message otherwise."""
    db = check_db(session)
    llm = await check_provider(settings)
    ok = db.ok and llm.reachable and not llm.missing_models
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if ok else "error", db=db, llm=llm, message=build_message(db, llm)
    )
