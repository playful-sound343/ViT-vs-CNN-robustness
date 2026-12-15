"""Pure-Python tests: no database needed."""
import io

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from app.inference import InputError, apply_corruption, decode_tile, preview_png
from app.schemas import CorruptionSpec
from app.seed import parse_condition
from robustness import sentinel2 as s2


def test_corruption_spec_normalises_and_validates():
    spec = CorruptionSpec(drop_bands=["b06", " B05", "B06"], drop_group="NIR (B08+B08A)")
    assert spec.drop_bands == ["B05", "B06"]
    assert spec.band_indices() == [4, 5, 7, 12]
    assert not spec.is_clean()
    with pytest.raises(ValidationError):
        CorruptionSpec(drop_bands=["B99"])
    with pytest.raises(ValidationError):
        CorruptionSpec(drop_group="Ultraviolet")
    with pytest.raises(ValidationError):
        CorruptionSpec(drop_bands=s2.BAND_NAMES)
    with pytest.raises(ValidationError):
        CorruptionSpec(noise_severity=-1)
    assert CorruptionSpec().is_clean()
    assert CorruptionSpec().as_record() == {}


def test_apply_corruption_matches_study_functions():
    img = torch.rand(13, 64, 64)
    assert torch.equal(apply_corruption(img, CorruptionSpec()), img)
    assert torch.equal(apply_corruption(img, CorruptionSpec(drop_group="Red Edge (B05-B07)")),
                       s2.band_group_dropout(img, [4, 5, 6]))
    assert torch.equal(apply_corruption(img, CorruptionSpec(haze_depth=0.5)), s2.atmospheric_haze(img, 0.5))
    a = apply_corruption(img, CorruptionSpec(noise_severity=2, noise_seed=3))
    b = apply_corruption(img, CorruptionSpec(noise_severity=2, noise_seed=3))
    c = apply_corruption(img, CorruptionSpec(noise_severity=2, noise_seed=4))
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert float(a.min()) >= 0 and float(a.max()) <= 1


def test_decode_tile_accepts_both_layouts_and_resizes():
    arr = np.random.default_rng(0).integers(0, 4000, size=(32, 32, 13), dtype=np.uint16)
    buf = io.BytesIO()
    np.save(buf, arr)
    hwc = decode_tile(buf.getvalue())
    buf = io.BytesIO()
    np.save(buf, arr.transpose(2, 0, 1))
    chw = decode_tile(buf.getvalue())
    assert hwc.shape == chw.shape == (13, 64, 64)
    assert torch.allclose(hwc, chw)


@pytest.mark.parametrize("shape", [(64, 64, 3), (64, 64), (4, 4, 13), (13, 600, 600)])
def test_decode_tile_rejects_wrong_shapes(shape):
    buf = io.BytesIO()
    np.save(buf, np.zeros(shape, dtype=np.uint16))
    with pytest.raises(InputError):
        decode_tile(buf.getvalue())


def test_decode_tile_rejects_garbage():
    with pytest.raises(InputError):
        decode_tile(b"not an image")


def test_preview_is_png():
    assert preview_png(torch.rand(13, 64, 64))[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("column,kind,bands", [
    ("clean_acc", "clean", None),
    ("drop_B08A", "band_dropout", [12]),
    ("group_Red_Edge_B05-B07", "band_group", [4, 5, 6]),
    ("group_NDVI_Red+NIR", "band_group", [3, 7]),
    ("noise_sev5.0", "sensor_noise", None),
    ("haze_od0.35", "haze", None),
])
def test_parse_condition(column, kind, bands):
    c = parse_condition(column)
    assert c["kind"] == kind and c["band_indices"] == bands


def test_parse_condition_rejects_unknown():
    with pytest.raises(ValueError):
        parse_condition("blur_3")
