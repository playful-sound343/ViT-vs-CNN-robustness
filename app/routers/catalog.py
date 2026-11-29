import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy import select

from app.config import get_settings
from app.deps import SessionDep
from app.inference import decode_tile, preview_png, registry
from app.models import Dataset, MLModel
from app.schemas import DatasetOut, ModelOut, SampleOut
from app.seed import DATASET_SLUG
from robustness import sentinel2 as s2

router = APIRouter(prefix="/api/v1", tags=["catalog"])

SAMPLE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def sample_path(name: str) -> Path:
    path = get_settings().samples_dir / f"{name}.tif"
    if not SAMPLE_NAME.fullmatch(name) or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown sample '{name}'; see GET /api/v1/samples")
    return path


def _model_out(m: MLModel) -> ModelOut:
    return ModelOut(slug=m.slug, architecture=m.architecture.name, family=m.architecture.family, seed=m.seed,
                    checkpoint_file=m.checkpoint_file, checkpoint_sha256=m.checkpoint_sha256,
                    params_count=m.params_count, is_active=m.is_active, loaded=registry.get(m.slug) is not None)


@router.get("/dataset", response_model=DatasetOut, summary="Bands, classes and band groups of 13-band EuroSAT")
def dataset(session: SessionDep) -> DatasetOut:
    ds = session.scalar(select(Dataset).where(Dataset.slug == DATASET_SLUG))
    if ds is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Database not seeded")
    return DatasetOut(
        slug=ds.slug, name=ds.name, num_bands=ds.num_bands, image_size=ds.image_size,
        bands=ds.bands, classes=[c.name for c in ds.classes],
        band_groups={g: [s2.BAND_NAMES[i] for i in idx] for g, idx in s2.BAND_GROUPS.items()},
    )


@router.get("/models", response_model=list[ModelOut], summary="Registered models")
def list_models(session: SessionDep, active_only: bool = True) -> list[ModelOut]:
    stmt = select(MLModel).order_by(MLModel.seed, MLModel.slug)
    if active_only:
        stmt = stmt.where(MLModel.is_active)
    return [_model_out(m) for m in session.scalars(stmt)]


@router.get("/models/{slug}", response_model=ModelOut)
def get_model(slug: str, session: SessionDep) -> ModelOut:
    m = session.scalar(select(MLModel).where(MLModel.slug == slug))
    if m is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown model '{slug}'")
    return _model_out(m)


@router.get("/samples", response_model=list[SampleOut],
            summary="Bundled test-split tiles, one per class (names are the true class)")
def samples() -> list[SampleOut]:
    files = sorted(get_settings().samples_dir.glob("*.tif"))
    return [SampleOut(name=f.stem, true_class=f.stem, preview_url=f"/api/v1/samples/{f.stem}/preview.png")
            for f in files if f.stem in s2.CLASS_NAMES]


@router.get("/samples/{name}/preview.png", response_class=Response,
            responses={200: {"content": {"image/png": {}}}}, summary="True-colour preview of a sample")
def sample_preview(name: str) -> Response:
    png = preview_png(decode_tile(sample_path(name).read_bytes()))
    return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})
