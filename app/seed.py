"""Idempotent loading of reference data and study results into the database.

Re-running is safe: every insert is an upsert keyed on a natural key.
"""
import csv
import re
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models import Architecture, Band, ClassLabel, Condition, Dataset, SeedResult, StatisticalTest
from robustness import sentinel2 as s2

DATASET_SLUG = "eurosat-ms"


@dataclass
class SeedReport:
    conditions: int
    seed_results: int
    statistical_tests: int


def _group_slug(label: str) -> str:
    # "Red Edge (B05-B07)" -> "group_Red_Edge_B05-B07", matching the per-seed CSV columns.
    return "group_" + label.replace(" (", "_").replace(")", "").replace(" ", "_")


GROUP_BY_SLUG = {_group_slug(label): (label, idx) for label, idx in s2.BAND_GROUPS.items()}


def parse_condition(column: str) -> dict:
    """Map a per-seed CSV column to a condition row."""
    if column in ("clean", "clean_acc"):
        return {"slug": "clean", "kind": "clean", "label": "Clean", "parameter": None, "band_indices": None}
    if m := re.fullmatch(r"drop_(B\w+)", column):
        band = m.group(1)
        return {"slug": column, "kind": "band_dropout", "label": f"Band {band} removed", "parameter": None,
                "band_indices": [s2.BAND_NAMES.index(band)]}
    if column in GROUP_BY_SLUG:
        label, idx = GROUP_BY_SLUG[column]
        return {"slug": column, "kind": "band_group", "label": f"{label} removed", "parameter": None,
                "band_indices": list(idx)}
    if m := re.fullmatch(r"noise_sev([\d.]+)", column):
        return {"slug": column, "kind": "sensor_noise", "label": f"Sensor noise x{m.group(1)}",
                "parameter": float(m.group(1)), "band_indices": None}
    if m := re.fullmatch(r"haze_od([\d.]+)", column):
        return {"slug": column, "kind": "haze", "label": f"Haze, optical depth {m.group(1)}",
                "parameter": float(m.group(1)), "band_indices": None}
    raise ValueError(f"Unrecognised condition column: {column}")


def _upsert(session: Session, model, rows: list[dict], keys: list[str]) -> None:
    if not rows:
        return
    stmt = insert(model).values(rows)
    update = {c: stmt.excluded[c] for c in rows[0] if c not in keys}
    stmt = stmt.on_conflict_do_update(index_elements=keys, set_=update) if update else stmt.on_conflict_do_nothing(index_elements=keys)
    session.execute(stmt)


def seed_reference(session: Session) -> int:
    _upsert(session, Dataset, [{"slug": DATASET_SLUG, "name": "EuroSAT 13-band (Sentinel-2)",
                                "num_bands": s2.IN_CHANNELS, "image_size": s2.IMAGE_SIZE}], ["slug"])
    dataset_id = session.scalar(select(Dataset.id).where(Dataset.slug == DATASET_SLUG))
    _upsert(session, Band, [
        {"dataset_id": dataset_id, "idx": i, "name": b["name"], "wavelength_nm": b["wl"], "snr": b["snr"],
         "read_noise": b["read"]} for i, b in enumerate(s2.BAND_META)], ["dataset_id", "idx"])
    _upsert(session, ClassLabel, [
        {"dataset_id": dataset_id, "idx": i, "name": n} for i, n in enumerate(s2.CLASS_NAMES)], ["dataset_id", "idx"])
    _upsert(session, Architecture, [
        {"name": name, "family": spec["family"], "timm_name": spec["timm_name"]}
        for name, spec in s2.ARCHITECTURES.items()], ["name"])
    return dataset_id


def seed_results(session: Session, results_dir: Path) -> SeedReport:
    per_seed = results_dir / "per_seed_results.csv"
    final = results_dir / "final_stats.csv"
    with per_seed.open(newline="") as f:
        rows = list(csv.DictReader(f))
    columns = [c for c in rows[0] if c not in ("seed", "model")]

    _upsert(session, Condition, [parse_condition(c) for c in columns], ["slug"])
    cond_ids = dict(session.execute(select(Condition.slug, Condition.id)).all())
    arch_ids = dict(session.execute(select(Architecture.name, Architecture.id)).all())

    results = []
    for row in rows:
        if row["model"] not in arch_ids:
            raise ValueError(f"Unknown architecture in {per_seed.name}: {row['model']}")
        for c in columns:
            results.append({"architecture_id": arch_ids[row["model"]], "seed": int(row["seed"]),
                            "condition_id": cond_ids[parse_condition(c)["slug"]], "accuracy": float(row[c])})
    _upsert(session, SeedResult, results, ["architecture_id", "seed", "condition_id"])

    tests = []
    if final.exists():
        with final.open(newline="") as f:
            for row in csv.DictReader(f):
                sig_col = next((k for k in row if k.startswith("Significant")), None)
                tests.append({
                    "condition_id": cond_ids[parse_condition(row["Metric"])["slug"]],
                    "cnn_mean_pct": float(row["ResNet Mean (%)"]),
                    "cnn_ci_low_pct": float(row["ResNet CI Low (%)"]),
                    "cnn_ci_high_pct": float(row["ResNet CI High (%)"]),
                    "vit_mean_pct": float(row["ViT Mean (%)"]),
                    "vit_ci_low_pct": float(row["ViT CI Low (%)"]),
                    "vit_ci_high_pct": float(row["ViT CI High (%)"]),
                    "cohen_d": float(row["Cohen_d"]),
                    "effect_size": row["Effect Size"],
                    "p_value": float(row["p_value"]),
                    "p_value_bh": float(row["p_value_BH"]),
                    "significant": row[sig_col] == "True" if sig_col else float(row["p_value_BH"]) < 0.05,
                })
        _upsert(session, StatisticalTest, tests, ["condition_id"])

    return SeedReport(conditions=len(columns), seed_results=len(results), statistical_tests=len(tests))


def seed_all(session: Session, results_dir: Path) -> SeedReport:
    seed_reference(session)
    report = seed_results(session, results_dir)
    session.commit()
    return report
