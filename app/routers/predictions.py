import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select

from app.deps import SessionDep
from app.models import MLModel, Prediction
from app.schemas import ClassScore, LabelIn, PredictionOut, PredictionPage
from robustness import sentinel2 as s2

router = APIRouter(prefix="/api/v1/predictions", tags=["predictions"])


def _out(p: Prediction) -> PredictionOut:
    true_class = s2.CLASS_NAMES[p.true_idx] if p.true_idx is not None else None
    return PredictionOut(
        id=p.id, created_at=p.created_at, model=p.model.slug, source=p.source, image_sha256=p.image_sha256,
        corruption=p.corruption, predicted_class=s2.CLASS_NAMES[p.predicted_idx], confidence=float(p.confidence),
        top_k=[ClassScore(**t) for t in p.top_k], latency_ms=float(p.latency_ms), compare_group=p.compare_group,
        true_class=true_class, correct=None if p.true_idx is None else p.true_idx == p.predicted_idx,
        labeled_at=p.labeled_at, notes=p.notes,
    )


@router.get("", response_model=PredictionPage, summary="Prediction history, newest first")
def list_predictions(
    session: SessionDep,
    model: str | None = None,
    predicted_class: Annotated[str | None, Query(description="Filter by predicted class")] = None,
    corrupted: Annotated[bool | None, Query(description="Only corrupted (true) or clean (false) inputs")] = None,
    labeled: bool | None = None,
    compare_group: uuid.UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PredictionPage:
    filters = []
    if model:
        filters.append(Prediction.model_id == select(MLModel.id).where(MLModel.slug == model).scalar_subquery())
    if predicted_class:
        if predicted_class not in s2.CLASS_NAMES:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Unknown class; valid: {s2.CLASS_NAMES}")
        filters.append(Prediction.predicted_idx == s2.CLASS_NAMES.index(predicted_class))
    if corrupted is not None:
        empty = func.jsonb_build_object()
        filters.append(Prediction.corruption != empty if corrupted else Prediction.corruption == empty)
    if labeled is not None:
        filters.append(Prediction.true_idx.is_not(None) if labeled else Prediction.true_idx.is_(None))
    if compare_group:
        filters.append(Prediction.compare_group == compare_group)

    total = session.scalar(select(func.count()).select_from(Prediction).where(*filters))
    rows = session.scalars(select(Prediction).where(*filters)
                           .order_by(Prediction.created_at.desc(), Prediction.id).limit(limit).offset(offset))
    return PredictionPage(total=total, limit=limit, offset=offset, items=[_out(p) for p in rows])


def _get(session, prediction_id: uuid.UUID) -> Prediction:
    p = session.get(Prediction, prediction_id)
    if p is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Prediction not found")
    return p


@router.get("/{prediction_id}", response_model=PredictionOut)
def get_prediction(prediction_id: uuid.UUID, session: SessionDep) -> PredictionOut:
    return _out(_get(session, prediction_id))


@router.put("/{prediction_id}/label", response_model=PredictionOut,
            summary="Record the ground-truth class (feeds live accuracy and the confusion matrix)")
def label_prediction(prediction_id: uuid.UUID, body: LabelIn, session: SessionDep) -> PredictionOut:
    p = _get(session, prediction_id)
    p.true_idx = s2.CLASS_NAMES.index(body.true_class) if body.true_class else None
    if "notes" in body.model_fields_set:
        p.notes = body.notes
    session.commit()
    session.refresh(p)
    return _out(p)
