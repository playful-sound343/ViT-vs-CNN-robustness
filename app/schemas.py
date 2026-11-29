import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from robustness import sentinel2 as s2


class CorruptionSpec(BaseModel):
    """Corruptions from the study. Any combination can be applied; all are off by default."""

    model_config = ConfigDict(extra="forbid")

    drop_bands: list[str] = Field(default_factory=list, description="Sentinel-2 bands to zero, e.g. ['B05', 'B06'].")
    drop_group: str | None = Field(None, description=f"Band group to zero: one of {list(s2.BAND_GROUPS)}.")
    haze_depth: float | None = Field(None, ge=0, le=2, description="Rayleigh haze optical depth (study: 0.05-0.5).")
    noise_severity: float | None = Field(None, ge=0, le=20, description="Sensor noise multiple of real SNR (study: 1-10).")
    noise_seed: int | None = Field(None, ge=0, le=2**31 - 1, description="Seed for reproducible noise.")

    @field_validator("drop_bands")
    @classmethod
    def _bands(cls, v: list[str]) -> list[str]:
        v = [b.strip().upper() for b in v if b.strip()]
        unknown = sorted(set(v) - set(s2.BAND_NAMES))
        if unknown:
            raise ValueError(f"unknown band(s) {unknown}; valid: {s2.BAND_NAMES}")
        return sorted(set(v), key=s2.BAND_NAMES.index)

    @field_validator("drop_group")
    @classmethod
    def _group(cls, v: str | None) -> str | None:
        if v and v not in s2.BAND_GROUPS:
            raise ValueError(f"unknown band group; valid: {list(s2.BAND_GROUPS)}")
        return v or None

    @model_validator(mode="after")
    def _not_all_bands(self) -> "CorruptionSpec":
        if len(self.band_indices()) == s2.IN_CHANNELS:
            raise ValueError("cannot drop all 13 bands")
        return self

    def band_indices(self) -> list[int]:
        idx = {s2.BAND_NAMES.index(b) for b in self.drop_bands}
        if self.drop_group:
            idx |= set(s2.BAND_GROUPS[self.drop_group])
        return sorted(idx)

    def is_clean(self) -> bool:
        return not (self.band_indices() or self.haze_depth or self.noise_severity)

    def as_record(self) -> dict:
        return self.model_dump(exclude_none=True, exclude_defaults=True)


class ClassScore(BaseModel):
    class_name: str
    index: int
    probability: float


class ModelPrediction(BaseModel):
    prediction_id: uuid.UUID | None
    model: str
    architecture: str
    predicted_class: str
    confidence: float
    top_k: list[ClassScore]
    latency_ms: float


class PredictResponse(BaseModel):
    source: str
    image_sha256: str
    corruption: dict
    compare_group: uuid.UUID | None = None
    results: list[ModelPrediction]
    agreement: bool | None = Field(None, description="True when every model predicted the same class.")
    preview_clean: str | None = None
    preview_corrupted: str | None = None


class ModelOut(BaseModel):
    slug: str
    architecture: str
    family: str
    seed: int
    checkpoint_file: str
    checkpoint_sha256: str
    params_count: int
    is_active: bool
    loaded: bool


class BandOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    idx: int
    name: str
    wavelength_nm: int
    snr: int
    read_noise: float


class DatasetOut(BaseModel):
    slug: str
    name: str
    num_bands: int
    image_size: int
    bands: list[BandOut]
    classes: list[str]
    band_groups: dict[str, list[str]]


class SampleOut(BaseModel):
    name: str
    true_class: str
    preview_url: str


class PredictionOut(BaseModel):
    id: uuid.UUID
    created_at: datetime
    model: str
    source: str
    image_sha256: str
    corruption: dict
    predicted_class: str
    confidence: float
    top_k: list[ClassScore]
    latency_ms: float
    compare_group: uuid.UUID | None
    true_class: str | None
    correct: bool | None
    labeled_at: datetime | None
    notes: str | None


class PredictionPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[PredictionOut]


class LabelIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    true_class: str | None = Field(..., description="Ground-truth class name, or null to clear it.")
    notes: str | None = Field(None, max_length=2000)

    @field_validator("true_class")
    @classmethod
    def _cls(cls, v: str | None) -> str | None:
        if v is not None and v not in s2.CLASS_NAMES:
            raise ValueError(f"unknown class; valid: {s2.CLASS_NAMES}")
        return v


class ConditionOut(BaseModel):
    slug: str
    kind: str
    label: str
    parameter: float | None
    bands: list[str] | None


class SeedResultOut(BaseModel):
    condition: str
    architecture: str
    seed: int
    accuracy_pct: float


class SummaryRow(BaseModel):
    condition: str
    kind: str
    label: str
    parameter: float | None
    architecture: str
    n_seeds: int
    mean_pct: float
    std_pct: float
    min_pct: float
    max_pct: float
    drop_from_clean_pp: float


class StatisticsRow(BaseModel):
    condition: str
    kind: str
    label: str
    cnn_mean_pct: float
    cnn_ci: tuple[float, float]
    vit_mean_pct: float
    vit_ci: tuple[float, float]
    cohen_d: float
    effect_size: str
    p_value: float
    p_value_bh: float
    significant: bool


class WinnerRow(BaseModel):
    condition: str
    kind: str
    label: str
    parameter: float | None
    winner: str
    winner_mean_pct: float
    runner_up: str | None
    runner_up_mean_pct: float | None
    margin_pp: float | None
    p_value_bh: float | None
    significant: bool | None


class KindScoreboard(BaseModel):
    kind: str
    conditions: int
    wins: dict[str, int]
    significant_wins: dict[str, int]


class UsageRow(BaseModel):
    model: str
    architecture: str
    seed: int
    is_active: bool
    predictions: int
    labeled: int
    live_accuracy_pct: float | None
    mean_confidence_pct: float | None
    mean_latency_ms: float | None
    p95_latency_ms: float | None
    last_prediction_at: datetime | None


class ConfusionCell(BaseModel):
    model: str
    true_class: str
    predicted_class: str
    n: int


class ImportReport(BaseModel):
    conditions: int
    seed_results: int
    statistical_tests: int


class HealthOut(BaseModel):
    status: str
    database: str | None = None
    models_loaded: list[str] | None = None
