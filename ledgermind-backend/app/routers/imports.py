"""CSV upload endpoints: preview, start an import job, poll its progress."""

import json

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import ValidationError
from sqlmodel import Session, col, select

from app.config import Settings, get_settings
from app.db import get_session
from app.routers.auth import get_owned, uid
from app.models import ImportJob
from app.schemas import ColumnMapping, ImportJobOut, ImportPreview
from app.services import ingest

router = APIRouter(prefix="/imports", tags=["imports"])


async def _read_upload(file: UploadFile) -> bytes:
    content = await file.read()
    if not content:
        raise HTTPException(422, "empty file")
    try:
        ingest.check_size(content, get_settings().max_upload_mb)
    except ValueError as exc:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(exc)) from exc
    return content


def _mapping_from_form(raw: str | None, columns: list[str]) -> ColumnMapping:
    if raw:
        try:
            return ColumnMapping.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise HTTPException(422, f"invalid mapping: {exc}") from exc
    guessed = ingest.guess_mapping(columns)
    if guessed is None:
        raise HTTPException(
            422,
            f"could not guess a column mapping; send `mapping`. Columns: {', '.join(columns)}",
        )
    return guessed


@router.post("/preview", response_model=ImportPreview)
async def preview(file: UploadFile = File(...), user_id: int = Depends(uid)) -> ImportPreview:
    """Return the CSV's columns, a guessed mapping and the first five rows."""
    df = ingest.read_csv(await _read_upload(file))
    return ImportPreview(
        columns=list(df.columns), mapping=ingest.guess_mapping(list(df.columns)),
        sample=df.head(5).to_dict(orient="records"),
    )


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def create_import(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    mapping: str | None = Form(None, description="ColumnMapping as JSON; guessed when omitted"),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    user_id: int = Depends(uid),
) -> dict[str, int]:
    """Parse the CSV now (so mapping errors return 422), then store and categorize in the background."""
    df = ingest.read_csv(await _read_upload(file))
    col_map = _mapping_from_form(mapping, list(df.columns))
    try:
        rows = ingest.parse_rows(df, col_map)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    job = ingest.create_job(session, user_id, file.filename or "upload.csv", len(rows))
    assert job.id is not None
    background.add_task(ingest.run_import, job.id, rows, settings.default_currency)
    return {"job_id": job.id}


@router.get("", response_model=list[ImportJobOut])
def list_jobs(session: Session = Depends(get_session), user_id: int = Depends(uid)) -> list[ImportJob]:
    """The user's most recent import jobs first."""
    return list(session.exec(select(ImportJob).where(ImportJob.user_id == user_id)
                             .order_by(col(ImportJob.id).desc()).limit(50)).all())


@router.get("/{job_id}", response_model=ImportJobOut)
def get_job(job_id: int, session: Session = Depends(get_session), user_id: int = Depends(uid)) -> ImportJob:
    """Progress and status of one import job."""
    return get_owned(session, ImportJob, job_id, user_id, "import job")
