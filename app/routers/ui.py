"""Server-rendered UI (Jinja2 + HTMX + Chart.js). Thin layer over the same services as the API."""

import html
import json
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from sqlmodel import Session, col, select

from app.config import Settings, get_settings
from app.db import get_session
from app.models import Anomaly, ImportJob, Transaction, User
from app.routers.anomalies import sort_key, to_out
from app.routers.auth import COOKIE, attempt_counted, attempts_wait, get_owned
from app.routers.insights import DEFAULT_MONTHS, _generate, resolve_period
from app.routers.stats import summary
from app.routers.transactions import filtered, month_bounds
from app.schemas import ColumnMapping
from app.services import anomalies, auth, categorizer, ingest, insights
from app.services.ratelimit import limiter
from app.services.facts import month_name, period_name
from app.taxonomy import CATEGORIES

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "templates"))

# Fixed category -> chart colour slot, so a category keeps its colour across months.
CHART_SLOTS = ("Rent", "Groceries", "Shopping", "Dining", "Transfers", "Transport", "Utilities")
MAPPING_FIELDS = ("date", "description", "amount", "debit", "credit", "currency")


def md_to_html(text: str) -> str:
    """Render the report's small Markdown subset (## headings, - bullets, paragraphs) safely."""
    out: list[str] = []
    in_list = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("- ") or line.startswith("* "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{html.escape(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if line.startswith("#"):
            out.append(f"<h3>{html.escape(line.lstrip('#').strip())}</h3>")
        elif line:
            out.append(f"<p>{html.escape(line)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


templates.env.filters["md"] = md_to_html
templates.env.filters["money"] = lambda x: "–" if x is None else f"{x:,.0f}"


def ui_user(request: Request, session: Session = Depends(get_session)) -> User:
    """The user logged in through the cookie; otherwise redirect to the login page (HTMX too)."""
    token = request.cookies.get(COOKIE)
    user = auth.user_for_token(session, token) if token else None
    if user is None:
        raise HTTPException(status.HTTP_303_SEE_OTHER, headers={"Location": "/ui/login", "HX-Redirect": "/ui/login"})
    request.state.user = user
    return user


def ui_uid(user: User = Depends(ui_user)) -> int:
    """The logged-in user's id, for the HTML pages."""
    assert user.id is not None
    return user.id


def _review_count(session: Session, user_id: int) -> int:
    return len(session.exec(select(Transaction.id).where(
        Transaction.user_id == user_id, col(Transaction.needs_review).is_(True))).all())


def render(request: Request, name: str, session: Session, **ctx: Any) -> HTMLResponse:
    """Render a template with the shared layout context (the user, when logged in)."""
    user = getattr(request.state, "user", None)
    shared = {"user": user, "review_count": _review_count(session, user.id) if user else 0}
    return templates.TemplateResponse(request, name, {**shared, **ctx})


def _anomaly_cards(session: Session, user_id: int, month: str) -> list[dict[str, Any]]:
    rows = session.exec(select(Anomaly).where(Anomaly.user_id == user_id, Anomaly.month == month,
                                              col(Anomaly.dismissed).is_(False))).all()
    cards = []
    currency = get_settings().default_currency
    for a in sorted((to_out(r) for r in rows), key=sort_key):
        rule_text = insights.template_explanation({"type": a.type, **a.details}, currency)
        cards.append({**a.model_dump(), "rule_text": rule_text})
    return cards


# --------------------------------------------------------------------------- dashboard


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request, month: str | None = None, session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Totals, category doughnut, monthly trend, anomaly cards and the insight report."""
    if month:
        month_bounds(month)
    stats = summary(session, user_id, month)
    month = stats["month"]
    chart = {
        "slots": list(CHART_SLOTS),
        "by_category": stats["by_category"],
        "trend": stats["trend"],
    }
    return render(request, "dashboard.html", session, stats=stats, month=month, chart_json=json.dumps(chart),
                  anomalies=_anomaly_cards(session, user_id, month) if month else [],
                  **(insight_context(session, user_id, month) if month else {"insight": None}))


@router.post("/ui/anomalies/run", response_class=HTMLResponse)
def ui_run_anomalies(request: Request, month: str = Form(...), session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Run detectors and return the refreshed card list."""
    month_bounds(month)
    anomalies.run_detectors(session, user_id, month)
    return render(request, "partials/anomalies.html", session, anomalies=_anomaly_cards(session, user_id, month),
                  month=month)


@router.post("/ui/anomalies/{anomaly_id}/dismiss", response_class=HTMLResponse)
def ui_dismiss(anomaly_id: int, session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Dismiss as expected; the card is removed client-side."""
    a = get_owned(session, Anomaly, anomaly_id, user_id, "anomaly")
    anomalies.dismiss(session, a, allow=True)
    return HTMLResponse("")


def insight_context(session: Session, user_id: int, period: str) -> dict[str, Any]:
    """Template variables for the report card of a period key ('2026-11' or '2026-10,2026-11')."""
    ins = insights.get_insight(session, user_id, period)
    months = period.split(",")
    return {"insight": ins, "facts": json.loads(ins.facts_json) if ins and ins.facts_json != "{}" else None,
            "period": period, "period_name": period_name(months), "selected": months,
            "all_months": [(m, month_name(m)) for m in summary(session, user_id, None)["months"]],
            "default_months": DEFAULT_MONTHS}


def insight_panel(request: Request, session: Session, user_id: int, period: str) -> HTMLResponse:
    """The report card for a period key, with the month picker."""
    return render(request, "partials/insight.html", session, **insight_context(session, user_id, period))


@router.post("/ui/insights", response_class=HTMLResponse)
async def ui_generate_for_months(request: Request, background: BackgroundTasks,
                                 session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Generate a report for the ticked months (none ticked = the latest two)."""
    months = [str(m) for m in (await request.form()).getlist("months")]
    return ui_generate_insight(request, ",".join(months), background, session, user_id)


@router.post("/ui/insights/{month}", response_class=HTMLResponse)
def ui_generate_insight(request: Request, month: str, background: BackgroundTasks,
                        session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Start report generation; the returned partial polls until it is done."""
    period = resolve_period(session, user_id, [m for m in month.split(",") if m])
    insights.mark_running(session, user_id, period)
    background.add_task(_generate, user_id, period)
    return insight_panel(request, session, user_id, period)


@router.get("/ui/insights/{month}", response_class=HTMLResponse)
def ui_insight(request: Request, month: str, session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Insight panel (polled while running)."""
    return insight_panel(request, session, user_id, resolve_period(session, user_id, month.split(",")))


# --------------------------------------------------------------------------- transactions


@router.get("/ui/transactions", response_class=HTMLResponse)
def ui_transactions(request: Request, month: str | None = None, category: str | None = None,
                    review: bool = False, session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Filterable table with inline category edit."""
    month = month or None
    category = category or None
    stmt = filtered(user_id, month, category, True if review else None)
    rows = session.exec(stmt.order_by(col(Transaction.date).desc(), col(Transaction.id).desc()).limit(1000)).all()
    months = summary(session, user_id, None)["months"]
    return render(request, "transactions.html", session, rows=rows, categories=CATEGORIES, months=months,
                  month=month, category=category, review=review)


@router.patch("/ui/transactions/{txn_id}", response_class=HTMLResponse)
def ui_correct(request: Request, txn_id: int, category: str = Form(...),
               session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Inline correction: same path as PATCH /transactions/{id}; returns the updated row."""
    txn = get_owned(session, Transaction, txn_id, user_id, "transaction")
    try:
        _, vector_ok = categorizer.apply_correction(session, txn, category)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return render(request, "partials/txn_row.html", session, t=txn, categories=CATEGORIES,
                  flash="saved" if vector_ok else "saved (vector store offline)")


# --------------------------------------------------------------------------- upload


@router.get("/ui/upload", response_class=HTMLResponse)
def ui_upload(request: Request, session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Upload form and recent imports."""
    jobs = session.exec(select(ImportJob).where(ImportJob.user_id == user_id)
                        .order_by(col(ImportJob.id).desc()).limit(10)).all()
    return render(request, "upload.html", session, jobs=jobs)


@router.post("/ui/upload/preview", response_class=HTMLResponse)
async def ui_preview(request: Request, file: UploadFile = File(...), session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Show the detected columns with a pre-filled mapping form."""
    content = await file.read()
    try:
        ingest.check_size(content, get_settings().max_upload_mb)
        df = ingest.read_csv(content)
    except Exception as exc:  # noqa: BLE001 - show any CSV parse error to the user
        return HTMLResponse(f'<p class="error">Could not read CSV: {html.escape(str(exc))}</p>')
    guess = ingest.guess_mapping(list(df.columns))
    # the file stays on the server; the form only carries a token
    return render(request, "partials/mapping.html", session, columns=list(df.columns), guess=guess,
                  sample=df.head(5).to_dict(orient="records"), filename=file.filename,
                  token=ingest.stash_upload(content), fields=MAPPING_FIELDS)


@router.post("/ui/upload/start", response_class=HTMLResponse)
async def ui_start(request: Request, background: BackgroundTasks, session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid),
                   settings: Settings = Depends(get_settings)) -> HTMLResponse:
    """Start the import job from the mapping form; returns a polling progress panel."""
    form = await request.form()
    mapping_raw = {f: (form.get(f) or None) for f in MAPPING_FIELDS}
    mapping_raw["date_format"] = form.get("date_format") or None
    mapping_raw["dayfirst"] = {"day": True, "month": False}.get(str(form.get("date_order")))  # else auto-detect
    mapping_raw["negate_amount"] = form.get("negate_amount") == "on"
    token = str(form.get("token", ""))
    try:
        mapping = ColumnMapping.model_validate(mapping_raw)
        content = ingest.peek_upload(token)
        rows = ingest.parse_rows(ingest.read_csv(content), mapping)
    except (ValidationError, ValueError) as exc:
        return HTMLResponse(f'<p class="error">{html.escape(str(exc))}</p>')
    ingest.drop_upload(token)
    job = ingest.create_job(session, user_id, str(form.get("filename") or "upload.csv"), len(rows))
    assert job.id is not None
    background.add_task(ingest.run_import, job.id, rows, settings.default_currency)
    return render(request, "partials/job.html", session, job=job)


@router.get("/ui/imports/{job_id}", response_class=HTMLResponse)
def ui_job(request: Request, job_id: int, session: Session = Depends(get_session),
    user_id: int = Depends(ui_uid)) -> HTMLResponse:
    """Progress panel for an import (polled every second while running)."""
    job = get_owned(session, ImportJob, job_id, user_id, "import job")
    return render(request, "partials/job.html", session, job=job)


@router.get("/ui", include_in_schema=False)
def ui_root() -> RedirectResponse:
    """Convenience redirect."""
    return RedirectResponse("/")


# --------------------------------------------------------------------------- login (minimal, until the new frontend)


def _with_cookie(request: Request, session: Session, user: User) -> RedirectResponse:
    token, expires = auth.issue_token(session, user)
    resp = RedirectResponse("/", status.HTTP_303_SEE_OTHER)
    resp.set_cookie(COOKIE, token, expires=expires, httponly=True, samesite="lax",
                    secure=request.url.scheme == "https")
    return resp


@router.get("/ui/login", response_class=HTMLResponse)
def ui_login_page(request: Request, session: Session = Depends(get_session)) -> HTMLResponse:
    """Log in or register."""
    return render(request, "login.html", session, error=None)


@router.post("/ui/login", response_class=HTMLResponse)
def ui_login(request: Request, email: str = Form(...), password: str = Form(...),
             session: Session = Depends(get_session)) -> Response:
    """Log in and set the session cookie (same attempt limits as POST /auth/login)."""
    if wait := attempts_wait(request, "login", email):
        return render(request, "login.html", session, email=email,
                      error=f"Too many attempts. Try again in {-(-wait // 60)} minute(s).")
    user = auth.authenticate(session, email, password)
    if user is None:
        attempt_counted(request, "login", email)
        return render(request, "login.html", session, error="Wrong email or password.", email=email)
    limiter.clear(f"login:{email.strip().lower()}")
    return _with_cookie(request, session, user)


@router.post("/ui/register", response_class=HTMLResponse)
def ui_register(request: Request, email: str = Form(...), password: str = Form(...),
                session: Session = Depends(get_session)) -> Response:
    """Create an account, log in and set the session cookie."""
    try:
        user = auth.register(session, email, password)
    except ValueError as exc:
        return render(request, "login.html", session, error=str(exc).capitalize() + ".", email=email)
    return _with_cookie(request, session, user)


@router.post("/ui/logout")
def ui_logout(request: Request, session: Session = Depends(get_session)) -> RedirectResponse:
    """Revoke the cookie's token and go back to the login page."""
    if token := request.cookies.get(COOKIE):
        auth.revoke(session, token)
    resp = RedirectResponse("/ui/login", status.HTTP_303_SEE_OTHER)
    resp.delete_cookie(COOKIE)
    return resp
