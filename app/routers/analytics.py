from fastapi import APIRouter
from sqlalchemy import text

from app.deps import SessionDep
from app.schemas import ConfusionCell, UsageRow

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


@router.get("/usage", response_model=list[UsageRow],
            summary="Per-model traffic, latency (mean, p95), confidence and live accuracy on labelled predictions")
def usage(session: SessionDep) -> list[UsageRow]:
    rows = session.execute(text("SELECT * FROM v_model_usage ORDER BY seed, model")).mappings()
    return [UsageRow(**r) for r in rows]


@router.get("/confusion", response_model=list[ConfusionCell],
            summary="Confusion counts over labelled predictions")
def confusion(session: SessionDep, model: str | None = None) -> list[ConfusionCell]:
    rows = session.execute(text("""
        SELECT * FROM v_confusion
        WHERE CAST(:model AS text) IS NULL OR model = :model
        ORDER BY model, true_class, predicted_class
    """), {"model": model}).mappings()
    return [ConfusionCell(**r) for r in rows]
