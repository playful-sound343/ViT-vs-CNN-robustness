from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy import delete

from app.deps import SessionDep, SettingsDep, require_admin
from app.inference import registry
from app.models import Prediction
from app.schemas import ImportReport
from app.seed import seed_all

router = APIRouter(prefix="/api/v1/admin", tags=["admin"], dependencies=[Depends(require_admin)])


@router.post("/results/import", response_model=ImportReport,
             summary="Re-load results/*.csv into the database (idempotent upsert)")
def import_results(session: SessionDep, settings: SettingsDep) -> ImportReport:
    report = seed_all(session, settings.results_dir)
    return ImportReport(**report.__dict__)


@router.post("/models/reload", response_model=list[str], summary="Reload checkpoints from MODEL_DIR")
def reload_models(session: SessionDep, settings: SettingsDep) -> list[str]:
    return registry.load(settings, session)


@router.delete("/predictions", summary="Delete predictions older than N days (retention)")
def purge_predictions(session: SessionDep,
                      older_than_days: Annotated[int, Query(ge=1, le=3650)]) -> dict[str, int]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
    deleted = session.execute(delete(Prediction).where(Prediction.created_at < cutoff)).rowcount
    session.commit()
    return {"deleted": deleted}
