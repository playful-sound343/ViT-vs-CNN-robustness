"""Model registry, input decoding and corruption pipeline."""
import base64
import hashlib
import io
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from PIL import Image
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import Architecture, Dataset, MLModel
from app.schemas import CorruptionSpec
from app.seed import DATASET_SLUG
from robustness import sentinel2 as s2

log = logging.getLogger(__name__)

MAX_SIDE = 512  # largest accepted tile edge before resizing to 64x64
MIN_STRETCH = 0.06  # reflectance
SLUG_PREFIX = {"ResNet34": "resnet34", "ViT-S/16": "vit-s16"}


class InputError(ValueError):
    """The uploaded image cannot be used by the 13-band models."""


@dataclass
class LoadedModel:
    db_id: int
    slug: str
    architecture: str
    family: str
    seed: int
    sha256: str
    params: int
    net: torch.nn.Module


def checkpoint_name(architecture: str, seed: int) -> str:
    return f"seed{seed}_{architecture.replace('/', '_')}.pth"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    log.info("Downloading %s", url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:  # noqa: S310 (operator-configured URL)
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, LoadedModel] = {}
        self._lock = threading.Lock()

    @property
    def models(self) -> dict[str, LoadedModel]:
        return self._models

    def get(self, slug: str) -> LoadedModel | None:
        return self._models.get(slug)

    def load(self, settings: Settings, session: Session) -> list[str]:
        """Load every available checkpoint for the configured seeds and register it in ml_models."""
        torch.set_num_threads(settings.torch_threads)
        dataset_id = session.scalar(select(Dataset.id).where(Dataset.slug == DATASET_SLUG))
        if dataset_id is None:
            raise RuntimeError("Reference data missing: run `python -m app.cli seed` first")
        arch_rows = {a.name: a for a in session.scalars(select(Architecture))}

        loaded: dict[str, LoadedModel] = {}
        for seed in settings.seeds:
            for arch in s2.ARCHITECTURES:
                path = settings.model_dir / checkpoint_name(arch, seed)
                if not path.exists() and settings.model_base_url:
                    _download(f"{settings.model_base_url.rstrip('/')}/{path.name}", path)
                if not path.exists():
                    log.warning("Checkpoint not found, skipping: %s", path)
                    continue
                net = s2.build_model(arch)
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                net.eval()
                slug = f"{SLUG_PREFIX[arch]}-seed{seed}"
                sha = _sha256(path)
                params = sum(p.numel() for p in net.parameters())
                stmt = insert(MLModel).values(
                    slug=slug, architecture_id=arch_rows[arch].id, dataset_id=dataset_id, seed=seed,
                    checkpoint_file=path.name, checkpoint_sha256=sha, params_count=params, is_active=True,
                )
                stmt = stmt.on_conflict_do_update(index_elements=["slug"], set_={
                    "checkpoint_file": stmt.excluded.checkpoint_file,
                    "checkpoint_sha256": stmt.excluded.checkpoint_sha256,
                    "params_count": stmt.excluded.params_count,
                    "is_active": True,
                }).returning(MLModel.id)
                db_id = session.execute(stmt).scalar_one()
                loaded[slug] = LoadedModel(db_id, slug, arch, arch_rows[arch].family, seed, sha, params, net)
                log.info("Loaded %s (%s, sha256 %s...)", slug, path.name, sha[:12])

        session.execute(update(MLModel).where(MLModel.slug.not_in(list(loaded) or [""])).values(is_active=False))
        session.commit()
        with self._lock:
            self._models = loaded
        return sorted(loaded)

    @torch.inference_mode()
    def predict(self, slug: str, reflectance: torch.Tensor) -> tuple[torch.Tensor, float]:
        model = self._models[slug]
        x = s2.normalize_ms(reflectance).unsqueeze(0)
        start = time.perf_counter()
        probs = model.net(x).softmax(dim=1)[0]
        return probs, (time.perf_counter() - start) * 1000


def decode_tile(data: bytes) -> torch.Tensor:
    """Decode a 13-band GeoTIFF / TIFF (or .npy) into a (13, 64, 64) reflectance tensor."""
    try:
        if data[:6] == b"\x93NUMPY":
            arr = np.load(io.BytesIO(data), allow_pickle=False)
        else:
            arr = tifffile.imread(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001 - any decoder failure is a bad upload
        raise InputError("Could not decode the file. Upload a 13-band Sentinel-2 TIFF (EuroSAT_MS format).") from exc

    if arr.ndim != 3 or s2.IN_CHANNELS not in (arr.shape[0], arr.shape[-1]):
        raise InputError(f"Expected 13 spectral bands, got an array of shape {tuple(arr.shape)}. "
                         "These models need all 13 Sentinel-2 bands, so RGB images are not accepted.")
    if not np.issubdtype(arr.dtype, np.number):
        raise InputError("Pixel values must be numeric.")
    img = s2.to_reflectance(arr)
    h, w = img.shape[-2:]
    if min(h, w) < 8 or max(h, w) > MAX_SIDE:
        raise InputError(f"Tile must be between 8 and {MAX_SIDE} pixels per side, got {h}x{w}.")
    if (h, w) != (s2.IMAGE_SIZE, s2.IMAGE_SIZE):
        img = F.interpolate(img[None], size=(s2.IMAGE_SIZE, s2.IMAGE_SIZE), mode="bilinear", align_corners=False)[0]
    return img


def apply_corruption(img: torch.Tensor, spec: CorruptionSpec) -> torch.Tensor:
    """Apply the study's corruptions in physical order: atmosphere, then sensor, then missing bands."""
    out = img
    if spec.haze_depth:
        out = s2.atmospheric_haze(out, spec.haze_depth)
    if spec.noise_severity:
        gen = torch.Generator().manual_seed(spec.noise_seed) if spec.noise_seed is not None else None
        out = s2.sentinel2_full_noise(out, spec.noise_severity, generator=gen)
    bands = spec.band_indices()
    if bands:
        out = s2.band_group_dropout(out, bands)
    return out


def stretch_for(img: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-band 2-98 percentile range of B04/B03/B02, used to render clean and corrupted alike."""
    rgb = img[[3, 2, 1]].reshape(3, -1).numpy()
    lo = np.percentile(rgb, 2, axis=1)[:, None, None]
    hi = np.percentile(rgb, 98, axis=1)[:, None, None]
    # A minimum range keeps very dark tiles (water) from blowing noise up into pure static.
    return lo, np.maximum(hi, lo + MIN_STRETCH)


def preview_png(img: torch.Tensor, stretch: tuple[np.ndarray, np.ndarray] | None = None, size: int = 256) -> bytes:
    """True-colour (B04, B03, B02) PNG. Pass the clean tile's stretch so haze and noise stay visible."""
    lo, hi = stretch if stretch is not None else stretch_for(img)
    rgb = np.clip((img[[3, 2, 1]].numpy() - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    arr = (rgb.transpose(1, 2, 0) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).resize((size, size), Image.NEAREST).save(buf, format="PNG")
    return buf.getvalue()


def preview_data_uri(img: torch.Tensor, stretch: tuple[np.ndarray, np.ndarray] | None = None) -> str:
    return "data:image/png;base64," + base64.b64encode(preview_png(img, stretch)).decode()


registry = ModelRegistry()
