"""Dataset and output locations.

Override the defaults with environment variables, e.g. ``ROBUSTNESS_DATA_DIR=/path/to/data``.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ROBUSTNESS_DATA_DIR", ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("ROBUSTNESS_OUTPUT_DIR", ROOT / "outputs"))
RESULTS_DIR = ROOT / "results"

EUROSAT_RGB = str(DATA_DIR / "EuroSAT" / "2750")
EUROSAT_MS = str(DATA_DIR / "EuroSAT_MS" / "EuroSAT_MS")
UCMERCED = str(DATA_DIR / "UCmerced" / "UCMerced_LandUse" / "Images")

RGB_CHECKPOINTS = str(OUTPUT_DIR / "rgb")
MULTISPECTRAL_OUT = str(OUTPUT_DIR / "multispectral")
MULTISEED_OUT = str(OUTPUT_DIR / "multiseed")
UCMERCED_OUT = str(OUTPUT_DIR / "ucmerced")
