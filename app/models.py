"""Relational schema. Views, the prediction guard trigger and seed data live in the Alembic migration."""
import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger, Boolean, CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, Integer,
    Numeric, SmallInteger, String, Text, UniqueConstraint, func, text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    slug: Mapped[str] = mapped_column(String(50), unique=True)
    name: Mapped[str] = mapped_column(String(100))
    num_bands: Mapped[int] = mapped_column(SmallInteger, CheckConstraint("num_bands > 0", name="ck_datasets_num_bands"))
    image_size: Mapped[int] = mapped_column(SmallInteger)

    bands: Mapped[list["Band"]] = relationship(order_by="Band.idx", lazy="selectin")
    classes: Mapped[list["ClassLabel"]] = relationship(order_by="ClassLabel.idx", lazy="selectin")


class Band(Base):
    __tablename__ = "bands"
    __table_args__ = (UniqueConstraint("dataset_id", "name", name="uq_bands_dataset_name"),)

    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True)
    idx: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(10))
    wavelength_nm: Mapped[int] = mapped_column(Integer)
    snr: Mapped[int] = mapped_column(Integer)
    read_noise: Mapped[Decimal] = mapped_column(Numeric(8, 5))


class ClassLabel(Base):
    __tablename__ = "class_labels"
    __table_args__ = (UniqueConstraint("dataset_id", "name", name="uq_class_labels_dataset_name"),)

    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True)
    idx: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(50))


class Architecture(Base):
    __tablename__ = "architectures"
    __table_args__ = (CheckConstraint("family IN ('cnn', 'vit')", name="ck_architectures_family"),)

    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(50), unique=True)
    family: Mapped[str] = mapped_column(String(10))
    timm_name: Mapped[str] = mapped_column(String(100))


class MLModel(Base):
    __tablename__ = "ml_models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(50), unique=True)
    architecture_id: Mapped[int] = mapped_column(ForeignKey("architectures.id"))
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    seed: Mapped[int] = mapped_column(Integer)
    checkpoint_file: Mapped[str] = mapped_column(String(255))
    checkpoint_sha256: Mapped[str] = mapped_column(String(64))
    params_count: Mapped[int] = mapped_column(Integer)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=text("true"))
    registered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    architecture: Mapped[Architecture] = relationship(lazy="joined")


class Condition(Base):
    __tablename__ = "conditions"
    __table_args__ = (
        CheckConstraint("kind IN ('clean', 'band_dropout', 'band_group', 'sensor_noise', 'haze')", name="ck_conditions_kind"),
    )

    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    slug: Mapped[str] = mapped_column(String(50), unique=True)
    kind: Mapped[str] = mapped_column(String(20))
    label: Mapped[str] = mapped_column(String(100))
    parameter: Mapped[Decimal | None] = mapped_column(Numeric(8, 4))
    band_indices: Mapped[list[int] | None] = mapped_column(ARRAY(SmallInteger))


class SeedResult(Base):
    __tablename__ = "seed_results"
    __table_args__ = (
        UniqueConstraint("architecture_id", "seed", "condition_id", name="uq_seed_results_run"),
        CheckConstraint("accuracy >= 0 AND accuracy <= 1", name="ck_seed_results_accuracy"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    architecture_id: Mapped[int] = mapped_column(ForeignKey("architectures.id"))
    seed: Mapped[int] = mapped_column(Integer)
    condition_id: Mapped[int] = mapped_column(ForeignKey("conditions.id", ondelete="CASCADE"), index=True)
    accuracy: Mapped[Decimal] = mapped_column(Numeric(8, 6))


class StatisticalTest(Base):
    """Paired ResNet34 vs ViT-S/16 comparison per condition, from results/final_stats.csv."""

    __tablename__ = "statistical_tests"
    __table_args__ = (
        CheckConstraint("p_value BETWEEN 0 AND 1 AND p_value_bh BETWEEN 0 AND 1", name="ck_statistical_tests_p"),
    )

    condition_id: Mapped[int] = mapped_column(ForeignKey("conditions.id", ondelete="CASCADE"), primary_key=True)
    cnn_mean_pct: Mapped[Decimal] = mapped_column(Numeric(9, 5))
    cnn_ci_low_pct: Mapped[Decimal] = mapped_column(Numeric(9, 5))
    cnn_ci_high_pct: Mapped[Decimal] = mapped_column(Numeric(9, 5))
    vit_mean_pct: Mapped[Decimal] = mapped_column(Numeric(9, 5))
    vit_ci_low_pct: Mapped[Decimal] = mapped_column(Numeric(9, 5))
    vit_ci_high_pct: Mapped[Decimal] = mapped_column(Numeric(9, 5))
    cohen_d: Mapped[Decimal] = mapped_column(Numeric(10, 5))
    effect_size: Mapped[str] = mapped_column(String(20))
    p_value: Mapped[float] = mapped_column(Numeric(12, 10))
    p_value_bh: Mapped[float] = mapped_column(Numeric(12, 10))
    significant: Mapped[bool] = mapped_column(Boolean)
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Prediction(Base):
    """One inference. Append-only except for the ground-truth label (enforced by a trigger)."""

    __tablename__ = "predictions"
    __table_args__ = (
        ForeignKeyConstraint(["dataset_id", "predicted_idx"], ["class_labels.dataset_id", "class_labels.idx"],
                             name="fk_predictions_predicted_class"),
        ForeignKeyConstraint(["dataset_id", "true_idx"], ["class_labels.dataset_id", "class_labels.idx"],
                             name="fk_predictions_true_class"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_predictions_confidence"),
        CheckConstraint("latency_ms >= 0", name="ck_predictions_latency"),
        Index("ix_predictions_model_created", "model_id", text("created_at DESC")),
        Index("ix_predictions_image_sha256", "image_sha256"),
        Index("ix_predictions_compare_group", "compare_group", postgresql_where=text("compare_group IS NOT NULL")),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[int] = mapped_column(ForeignKey("ml_models.id"))
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    compare_group: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    source: Mapped[str] = mapped_column(String(255))
    image_sha256: Mapped[str] = mapped_column(String(64))
    corruption: Mapped[dict] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    predicted_idx: Mapped[int] = mapped_column(SmallInteger)
    confidence: Mapped[Decimal] = mapped_column(Numeric(7, 6))
    top_k: Mapped[list] = mapped_column(JSONB)
    latency_ms: Mapped[Decimal] = mapped_column(Numeric(10, 3))
    true_idx: Mapped[int | None] = mapped_column(SmallInteger)
    labeled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    notes: Mapped[str | None] = mapped_column(Text)

    model: Mapped[MLModel] = relationship(lazy="joined")
