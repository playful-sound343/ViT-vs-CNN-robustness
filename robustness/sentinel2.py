"""Sentinel-2 / 13-band EuroSAT primitives shared by the experiments and the API.

Band metadata, normalisation, the physical corruptions used in the robustness study, and the
model builders. Depends only on numpy, torch and timm so the API image stays small.
"""
import numpy as np
import timm
import torch

NUM_CLASSES = 10
IMAGE_SIZE = 64  # EuroSAT patches are 64x64
IN_CHANNELS = 13
REFLECTANCE_SCALE = 10000.0  # Sentinel-2 L1C digital numbers -> reflectance

CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake",
]

# Wavelength (nm), signal-to-noise ratio and detector read noise per band.
# Order matches the EuroSAT GeoTIFF channels: B8A is stored last.
BAND_META = [
    {"name": "B01",  "wl": 443,  "snr": 129, "read": 0.0030},
    {"name": "B02",  "wl": 490,  "snr": 154, "read": 0.0025},
    {"name": "B03",  "wl": 560,  "snr": 168, "read": 0.0023},
    {"name": "B04",  "wl": 665,  "snr": 142, "read": 0.0027},
    {"name": "B05",  "wl": 705,  "snr": 117, "read": 0.0033},
    {"name": "B06",  "wl": 740,  "snr": 89,  "read": 0.0043},
    {"name": "B07",  "wl": 783,  "snr": 105, "read": 0.0037},
    {"name": "B08",  "wl": 842,  "snr": 174, "read": 0.0022},
    {"name": "B09",  "wl": 940,  "snr": 114, "read": 0.0034},
    {"name": "B10",  "wl": 1375, "snr": 50,  "read": 0.0078},
    {"name": "B11",  "wl": 1610, "snr": 100, "read": 0.0039},
    {"name": "B12",  "wl": 2190, "snr": 100, "read": 0.0039},
    {"name": "B08A", "wl": 865,  "snr": 72,  "read": 0.0054},
]
BAND_NAMES = [b["name"] for b in BAND_META]
WAVELENGTHS = [b["wl"] for b in BAND_META]

BAND_GROUPS = {
    "Visible (B02-B04)":  [1, 2, 3],
    "Red Edge (B05-B07)": [4, 5, 6],
    "NIR (B08+B08A)":     [7, 12],
    "SWIR (B11-B12)":     [10, 11],
    "NDVI (Red+NIR)":     [3, 7],
    "NDWI (Green+NIR)":   [2, 7],
}

# Per-band normalisation statistics for 13-band EuroSAT reflectance.
BAND_MEANS = [0.0340, 0.0378, 0.0600, 0.0543, 0.0633, 0.1147,
              0.1381, 0.1328, 0.1438, 0.0300, 0.0010, 0.0696, 0.0465]
BAND_STDS = [0.0207, 0.0281, 0.0400, 0.0503, 0.0532, 0.0702,
             0.0797, 0.0786, 0.0830, 0.0219, 0.0045, 0.0513, 0.0387]

# timm model name and extra kwargs for each architecture in the study.
ARCHITECTURES = {
    "ResNet34": {"timm_name": "resnet34", "family": "cnn", "kwargs": {}},
    "ViT-S/16": {"timm_name": "vit_small_patch16_224", "family": "vit",
                 "kwargs": {"img_size": IMAGE_SIZE, "drop_rate": 0.10, "drop_path_rate": 0.10}},
}


def normalize_ms(img: torch.Tensor) -> torch.Tensor:
    """Standardise a (13, H, W) reflectance tensor with the EuroSAT band statistics."""
    mean = torch.tensor(BAND_MEANS, dtype=img.dtype).view(IN_CHANNELS, 1, 1)
    std = torch.tensor(BAND_STDS, dtype=img.dtype).view(IN_CHANNELS, 1, 1)
    return (img - mean) / std.clamp(min=1e-6)


def to_reflectance(arr: np.ndarray) -> torch.Tensor:
    """(13, H, W) or (H, W, 13) digital numbers -> (13, H, W) reflectance in [0, 1]."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == IN_CHANNELS and arr.shape[0] != IN_CHANNELS:
        arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(arr / REFLECTANCE_SCALE).clip(0, 1))


def sentinel2_full_noise(img: torch.Tensor, severity: float = 1.0,
                         generator: torch.Generator | None = None) -> torch.Tensor:
    """Shot + read noise per band: sigma = sqrt(signal / SNR + read^2) * severity."""
    out = img.clone()
    for i in range(min(img.shape[0], len(BAND_META))):
        snr = BAND_META[i]["snr"]
        read = BAND_META[i]["read"]
        signal = img[i].clamp(min=1e-6)
        sigma_shot = torch.sqrt(signal / snr)
        sigma_total = torch.sqrt(sigma_shot ** 2 + read ** 2) * severity
        noise = torch.randn(signal.shape, generator=generator, dtype=signal.dtype)
        out[i] = (signal + noise * sigma_total).clamp(0, 1)
    return out


def atmospheric_haze(img: torch.Tensor, optical_depth: float = 0.2) -> torch.Tensor:
    """Beer-Lambert attenuation plus path radiance, Rayleigh-weighted (~1/lambda^4)."""
    out = img.clone()
    channels = img.shape[0]
    wls = np.array(WAVELENGTHS[:channels])
    rayleigh = (560.0 / wls) ** 4
    rayleigh = rayleigh / rayleigh[2] if len(rayleigh) > 2 else rayleigh
    for i in range(channels):
        tau = optical_depth * rayleigh[i]
        transmittance = float(np.exp(-tau))
        path_radiance = (1.0 - transmittance) * 0.08
        out[i] = (img[i] * transmittance + path_radiance).clamp(0, 1)
    return out


def band_dropout(img: torch.Tensor, band_idx: int) -> torch.Tensor:
    out = img.clone()
    out[band_idx] = 0.0
    return out


def band_group_dropout(img: torch.Tensor, indices: list[int]) -> torch.Tensor:
    out = img.clone()
    for bi in indices:
        if bi < img.shape[0]:
            out[bi] = 0.0
    return out


def build_model(architecture: str, pretrained: bool = False, in_chans: int = IN_CHANNELS) -> torch.nn.Module:
    spec = ARCHITECTURES[architecture]
    return timm.create_model(spec["timm_name"], pretrained=pretrained, num_classes=NUM_CLASSES,
                             in_chans=in_chans, **spec["kwargs"])
