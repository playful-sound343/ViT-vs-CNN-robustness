import hashlib
import uuid
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from prometheus_client import Counter, Histogram
from pydantic import ValidationError
from sqlalchemy import select

from app.deps import SessionDep, SettingsDep
from app.inference import InputError, apply_corruption, decode_tile, preview_data_uri, registry, stretch_for
from app.models import Dataset, Prediction
from app.routers.catalog import sample_path
from app.schemas import ClassScore, CorruptionSpec, ModelPrediction, PredictResponse
from app.seed import DATASET_SLUG
from robustness import sentinel2 as s2

router = APIRouter(prefix="/api/v1", tags=["inference"])

PREDICTIONS = Counter("robustness_predictions_total", "Predictions served", ["model", "predicted_class", "corrupted"])
INFERENCE_SECONDS = Histogram("robustness_inference_seconds", "Model forward-pass time", ["model"],
                              buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))

FILE_HELP = "13-band Sentinel-2 tile (.tif as in EuroSAT_MS, or .npy), max 2 MB. Omit when using `sample`."


def _corruption(drop_bands: str | None, drop_group: str | None, haze_depth: float | None,
                noise_severity: float | None, noise_seed: int | None) -> CorruptionSpec:
    try:
        return CorruptionSpec(
            drop_bands=[b for b in (drop_bands or "").split(",") if b.strip()],
            drop_group=drop_group or None, haze_depth=haze_depth, noise_severity=noise_severity, noise_seed=noise_seed,
        )
    except ValidationError as exc:
        detail = [{"loc": ["body", *e["loc"]], "msg": e["msg"], "type": e["type"]} for e in exc.errors(include_url=False, include_context=False)]
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail) from None


def _read_input(file: UploadFile | None, sample: str | None, max_bytes: int) -> tuple[str, bytes]:
    if (file is None) == (sample is None):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Provide exactly one of `file` or `sample`")
    if sample is not None:
        path = sample_path(sample)
        return f"sample:{path.stem}", path.read_bytes()
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File exceeds {max_bytes} bytes")
    if not data:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Uploaded file is empty")
    return f"upload:{(file.filename or 'tile')[:200]}", data


def _run(session, settings, slugs: list[str], source: str, data: bytes, spec: CorruptionSpec, top_k: int,
         include_preview: bool, compare: bool) -> PredictResponse:
    try:
        clean = decode_tile(data)
    except InputError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from None
    img = apply_corruption(clean, spec)
    sha = hashlib.sha256(data).hexdigest()
    group = uuid.uuid4() if compare else None
    dataset_id = session.scalar(select(Dataset.id).where(Dataset.slug == DATASET_SLUG))

    results = []
    for slug in slugs:
        model = registry.get(slug)
        probs, ms = registry.predict(slug, img)
        values, indices = probs.topk(top_k)
        top = [ClassScore(class_name=s2.CLASS_NAMES[i], index=i, probability=round(float(p), 6))
               for p, i in zip(values.tolist(), indices.tolist())]
        pred_id = None
        if settings.store_predictions:
            row = Prediction(
                model_id=model.db_id, dataset_id=dataset_id, compare_group=group, source=source, image_sha256=sha,
                corruption=spec.as_record(), predicted_idx=top[0].index,
                confidence=Decimal(str(top[0].probability)), top_k=[t.model_dump() for t in top],
                latency_ms=Decimal(f"{ms:.3f}"),
            )
            session.add(row)
            session.flush()
            pred_id = row.id
        PREDICTIONS.labels(slug, top[0].class_name, str(not spec.is_clean()).lower()).inc()
        INFERENCE_SECONDS.labels(slug).observe(ms / 1000)
        results.append(ModelPrediction(
            prediction_id=pred_id, model=slug, architecture=model.architecture, predicted_class=top[0].class_name,
            confidence=top[0].probability, top_k=top, latency_ms=round(ms, 3)))
    session.commit()

    stretch = stretch_for(clean)
    return PredictResponse(
        source=source, image_sha256=sha, corruption=spec.as_record(), compare_group=group, results=results,
        agreement=len({r.predicted_class for r in results}) == 1 if len(results) > 1 else None,
        preview_clean=preview_data_uri(clean, stretch) if include_preview else None,
        preview_corrupted=preview_data_uri(img, stretch) if include_preview and not spec.is_clean() else None,
    )


DropBands = Annotated[str | None, Form(description="Comma-separated bands to zero, e.g. `B05,B06,B07`")]
DropGroup = Annotated[str | None, Form(description=f"One of: {', '.join(s2.BAND_GROUPS)}")]
HazeDepth = Annotated[float | None, Form(ge=0, le=2, description="Haze optical depth, e.g. 0.5")]
NoiseSeverity = Annotated[float | None, Form(ge=0, le=20, description="Sensor noise severity, e.g. 1")]
NoiseSeed = Annotated[int | None, Form(ge=0, description="Seed for reproducible noise")]
Sample = Annotated[str | None, Form(description="Name of a bundled sample, e.g. `Forest`")]
Tile = Annotated[UploadFile | None, File(description=FILE_HELP)]


@router.post("/predict", response_model=PredictResponse, summary="Classify a tile with one model")
def predict(
    session: SessionDep,
    settings: SettingsDep,
    model: Annotated[str, Form(description="Model slug from GET /api/v1/models")],
    file: Tile = None,
    sample: Sample = None,
    top_k: Annotated[int, Form(ge=1, le=10)] = 3,
    include_preview: Annotated[bool, Form()] = False,
    drop_bands: DropBands = None,
    drop_group: DropGroup = None,
    haze_depth: HazeDepth = None,
    noise_severity: NoiseSeverity = None,
    noise_seed: NoiseSeed = None,
) -> PredictResponse:
    if registry.get(model) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Model '{model}' is not loaded; see GET /api/v1/models")
    spec = _corruption(drop_bands, drop_group, haze_depth, noise_severity, noise_seed)
    source, data = _read_input(file, sample, settings.max_upload_bytes)
    return _run(session, settings, [model], source, data, spec, top_k, include_preview, compare=False)


@router.post("/compare", response_model=PredictResponse,
             summary="Run the same (optionally corrupted) tile through every loaded model")
def compare(
    session: SessionDep,
    settings: SettingsDep,
    file: Tile = None,
    sample: Sample = None,
    seed: Annotated[int | None, Form(description="Only use models trained with this seed")] = None,
    top_k: Annotated[int, Form(ge=1, le=10)] = 3,
    include_preview: Annotated[bool, Form()] = True,
    drop_bands: DropBands = None,
    drop_group: DropGroup = None,
    haze_depth: HazeDepth = None,
    noise_severity: NoiseSeverity = None,
    noise_seed: NoiseSeed = None,
) -> PredictResponse:
    slugs = sorted(s for s, m in registry.models.items() if seed is None or m.seed == seed)
    if not slugs:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No models are loaded")
    spec = _corruption(drop_bands, drop_group, haze_depth, noise_severity, noise_seed)
    source, data = _read_input(file, sample, settings.max_upload_bytes)
    return _run(session, settings, slugs, source, data, spec, top_k, include_preview, compare=True)
