import csv
import io
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from robustness import sentinel2 as s2

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- ops & catalog

def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok", "database": None, "models_loaded": None}
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["models_loaded"] == ["resnet34-seed42", "vit-s16-seed42"]
    assert "X-Request-ID" in ready.headers


def test_models_are_registered_with_checksums(client):
    models = client.get("/api/v1/models").json()
    assert [m["slug"] for m in models] == ["resnet34-seed42", "vit-s16-seed42"]
    assert all(len(m["checkpoint_sha256"]) == 64 and m["loaded"] for m in models)
    assert client.get("/api/v1/models/vit-s16-seed42").json()["family"] == "vit"
    assert client.get("/api/v1/models/nope").status_code == 404


def test_dataset(client):
    ds = client.get("/api/v1/dataset").json()
    assert ds["num_bands"] == 13 and len(ds["bands"]) == 13 and len(ds["classes"]) == 10
    assert ds["band_groups"]["Red Edge (B05-B07)"] == ["B05", "B06", "B07"]


def test_samples_and_preview(client):
    samples = client.get("/api/v1/samples").json()
    assert sorted(s["name"] for s in samples) == sorted(s2.CLASS_NAMES)
    r = client.get(samples[0]["preview_url"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.get("/api/v1/samples/..%2F..%2Fetc/preview.png").status_code == 404


# ---------------------------------------------------------------- inference

def test_predict_sample_is_stored(client):
    r = client.post("/api/v1/predict", data={"model": "resnet34-seed42", "sample": "Forest", "top_k": "5"})
    assert r.status_code == 200, r.text
    body = r.json()
    res = body["results"][0]
    probs = [t["probability"] for t in res["top_k"]]
    assert len(probs) == 5 and probs == sorted(probs, reverse=True) and sum(probs) <= 1.0001
    assert body["corruption"] == {} and body["preview_clean"] is None

    stored = client.get(f"/api/v1/predictions/{res['prediction_id']}").json()
    assert stored["model"] == "resnet34-seed42" and stored["source"] == "sample:Forest"
    assert stored["predicted_class"] == res["predicted_class"] and stored["true_class"] is None


def test_upload_tif_and_npy_give_identical_results(client, forest_tif):
    import tifffile

    arr = tifffile.imread(io.BytesIO(forest_tif))
    buf = io.BytesIO()
    np.save(buf, arr)
    a = client.post("/api/v1/predict", data={"model": "vit-s16-seed42"},
                    files={"file": ("forest.tif", forest_tif, "image/tiff")}).json()
    b = client.post("/api/v1/predict", data={"model": "vit-s16-seed42"},
                    files={"file": ("forest.npy", buf.getvalue(), "application/octet-stream")}).json()
    assert a["results"][0]["top_k"] == b["results"][0]["top_k"]
    assert a["source"] == "upload:forest.tif"


def test_noise_seed_makes_corruption_reproducible(client):
    data = {"model": "resnet34-seed42", "sample": "River", "noise_severity": "5", "noise_seed": "11", "top_k": "10"}
    a = client.post("/api/v1/predict", data=data).json()["results"][0]["top_k"]
    b = client.post("/api/v1/predict", data=data).json()["results"][0]["top_k"]
    c = client.post("/api/v1/predict", data={**data, "noise_seed": "12"}).json()["results"][0]["top_k"]
    assert a == b and a != c


@pytest.mark.parametrize("data,files,status", [
    ({"model": "missing", "sample": "Forest"}, None, 404),
    ({"model": "resnet34-seed42"}, None, 422),                                   # no input
    ({"model": "resnet34-seed42", "sample": "Forest"}, {"file": ("x.tif", b"x")}, 422),  # both inputs
    ({"model": "resnet34-seed42", "sample": "Atlantis"}, None, 404),
    ({"model": "resnet34-seed42", "sample": "Forest", "drop_bands": "B05,B99"}, None, 422),
    ({"model": "resnet34-seed42", "sample": "Forest", "drop_group": "Thermal"}, None, 422),
    ({"model": "resnet34-seed42", "sample": "Forest", "haze_depth": "5"}, None, 422),
    ({"model": "resnet34-seed42", "sample": "Forest", "drop_bands": ",".join(s2.BAND_NAMES)}, None, 422),
    ({"model": "resnet34-seed42"}, {"file": ("empty.tif", b"")}, 422),
])
def test_predict_rejects_bad_requests(client, data, files, status):
    assert client.post("/api/v1/predict", data=data, files=files).status_code == status


def test_rgb_upload_is_rejected_with_explanation(client):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "green").save(buf, format="TIFF")
    r = client.post("/api/v1/predict", data={"model": "resnet34-seed42"}, files={"file": ("rgb.tif", buf.getvalue())})
    assert r.status_code == 422 and "13" in r.json()["detail"]


def test_oversized_upload(client):
    r = client.post("/api/v1/predict", data={"model": "resnet34-seed42"},
                    files={"file": ("big.tif", b"\0" * 2_000_001)})
    assert r.status_code == 413


def test_compare_runs_every_model_and_groups_rows(client):
    r = client.post("/api/v1/compare", data={"sample": "SeaLake", "drop_group": "Red Edge (B05-B07)",
                                             "haze_depth": "0.2"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [x["model"] for x in body["results"]] == ["resnet34-seed42", "vit-s16-seed42"]
    assert body["corruption"] == {"drop_group": "Red Edge (B05-B07)", "haze_depth": 0.2}
    assert body["preview_clean"].startswith("data:image/png;base64,")
    assert body["preview_corrupted"] != body["preview_clean"]
    assert isinstance(body["agreement"], bool)

    page = client.get("/api/v1/predictions", params={"compare_group": body["compare_group"]}).json()
    assert page["total"] == 2
    assert {p["corruption"]["drop_group"] for p in page["items"]} == {"Red Edge (B05-B07)"}


# ---------------------------------------------------------------- history, labels, analytics

def test_prediction_filters_and_pagination(client):
    client.post("/api/v1/compare", data={"sample": "Highway"})
    clean = client.get("/api/v1/predictions", params={"corrupted": "false", "limit": 1}).json()
    corrupted = client.get("/api/v1/predictions", params={"corrupted": "true"}).json()
    everything = client.get("/api/v1/predictions", params={"limit": 200}).json()
    assert len(clean["items"]) == 1 and clean["items"][0]["corruption"] == {}
    assert all(p["corruption"] for p in corrupted["items"])
    assert clean["total"] + corrupted["total"] == everything["total"]
    by_model = client.get("/api/v1/predictions", params={"model": "vit-s16-seed42", "limit": 200}).json()
    assert by_model["total"] > 0 and {p["model"] for p in by_model["items"]} == {"vit-s16-seed42"}
    assert client.get("/api/v1/predictions", params={"predicted_class": "Moon"}).status_code == 422
    assert client.get("/api/v1/predictions/00000000-0000-0000-0000-000000000000").status_code == 404


def test_labeling_feeds_live_accuracy_and_confusion(client):
    pred = client.post("/api/v1/predict", data={"model": "resnet34-seed42", "sample": "Pasture"}).json()["results"][0]
    pid = pred["prediction_id"]

    labeled = client.put(f"/api/v1/predictions/{pid}/label", json={"true_class": "Pasture", "notes": "checked"}).json()
    assert labeled["true_class"] == "Pasture" and labeled["labeled_at"] is not None
    assert labeled["correct"] == (pred["predicted_class"] == "Pasture")

    usage = {u["model"]: u for u in client.get("/api/v1/analytics/usage").json()}
    assert usage["resnet34-seed42"]["labeled"] >= 1
    assert usage["resnet34-seed42"]["live_accuracy_pct"] is not None
    assert usage["resnet34-seed42"]["p95_latency_ms"] > 0

    cells = client.get("/api/v1/analytics/confusion", params={"model": "resnet34-seed42"}).json()
    assert any(c["true_class"] == "Pasture" and c["predicted_class"] == pred["predicted_class"] for c in cells)

    cleared = client.put(f"/api/v1/predictions/{pid}/label", json={"true_class": None}).json()
    assert cleared["true_class"] is None and cleared["labeled_at"] is None and cleared["notes"] == "checked"
    assert client.put(f"/api/v1/predictions/{pid}/label", json={"true_class": "Moon"}).status_code == 422


def test_predictions_are_append_only_in_the_database(client, engine):
    pid = client.post("/api/v1/predict", data={"model": "resnet34-seed42", "sample": "Forest"}).json()["results"][0]["prediction_id"]
    with engine.connect() as conn, pytest.raises(DBAPIError, match="append-only"):
        conn.execute(text("UPDATE predictions SET predicted_idx = 9 WHERE id = :id"), {"id": pid})
    with engine.connect() as conn, pytest.raises(DBAPIError):  # composite FK to class_labels
        conn.execute(text("UPDATE predictions SET true_idx = 42 WHERE id = :id"), {"id": pid})


# ---------------------------------------------------------------- experiment results

def _final_stats() -> dict[str, dict]:
    with (ROOT / "results" / "final_stats.csv").open() as f:
        return {r["Metric"]: r for r in csv.DictReader(f)}


def test_conditions(client):
    conds = client.get("/api/v1/experiments/conditions").json()
    assert len(conds) == 29
    groups = client.get("/api/v1/experiments/conditions", params={"kind": "band_group"}).json()
    assert {c["slug"]: c["bands"] for c in groups}["group_SWIR_B11-B12"] == ["B11", "B12"]


def test_sql_summary_matches_offline_statistics(client):
    stats = _final_stats()
    rows = client.get("/api/v1/experiments/summary").json()
    assert len(rows) == 58
    for r in rows:
        expected = float(stats[r["condition"]]["ResNet Mean (%)" if r["architecture"] == "ResNet34" else "ViT Mean (%)"])
        assert r["mean_pct"] == pytest.approx(expected, abs=1e-3)
        assert r["n_seeds"] == 3
    clean = [r for r in rows if r["condition"] == "clean"]
    assert all(r["drop_from_clean_pp"] == 0 for r in clean)


def test_winners_and_statistics(client):
    winners = {w["condition"]: w for w in client.get("/api/v1/experiments/winners").json()}
    assert len(winners) == 29
    assert winners["group_Red_Edge_B05-B07"]["winner"] == "ResNet34"
    assert winners["noise_sev1.0"]["winner"] == "ViT-S/16" and winners["noise_sev1.0"]["significant"]
    assert winners["clean"]["winner"] == "ResNet34" and winners["clean"]["significant"] is False

    significant = client.get("/api/v1/experiments/statistics", params={"significant_only": True}).json()
    assert len(significant) == sum(r["Significant (FDR<0.05)"] == "True" for r in _final_stats().values()) == 9
    ps = [s["p_value"] for s in client.get("/api/v1/experiments/statistics").json()]
    assert ps == sorted(ps)

    board = {b["kind"]: b for b in client.get("/api/v1/experiments/scoreboard").json()}
    assert sum(b["conditions"] for b in board.values()) == 29
    assert board["sensor_noise"]["wins"] == {"ViT-S/16": 4}


def test_raw_results_filter(client):
    rows = client.get("/api/v1/experiments/results", params={"condition": "clean", "architecture": "ResNet34"}).json()
    assert sorted(r["seed"] for r in rows) == [42, 123, 456]


# ---------------------------------------------------------------- admin & ops

def test_admin_requires_key(client, admin_headers):
    assert client.post("/api/v1/admin/results/import").status_code == 401
    assert client.post("/api/v1/admin/results/import", headers={"X-API-Key": "wrong"}).status_code == 401
    first = client.post("/api/v1/admin/results/import", headers=admin_headers).json()
    second = client.post("/api/v1/admin/results/import", headers=admin_headers).json()
    assert first == second == {"conditions": 29, "seed_results": 174, "statistical_tests": 29}
    assert len(client.get("/api/v1/experiments/results").json()) == 174  # upsert, no duplicates


def test_admin_reload_and_purge(client, admin_headers):
    assert client.post("/api/v1/admin/models/reload", headers=admin_headers).json() == ["resnet34-seed42", "vit-s16-seed42"]
    r = client.delete("/api/v1/admin/predictions", params={"older_than_days": 30}, headers=admin_headers)
    assert r.status_code == 200 and r.json() == {"deleted": 0}


def test_metrics(client):
    body = client.get("/metrics").text
    assert "robustness_predictions_total" in body and "http_request_duration_seconds" in body


def test_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]


def test_migrations_match_orm(engine):
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from app.models import Base

    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []


@pytest.mark.skipif(not os.environ.get("REAL_MODEL_DIR"), reason="needs trained checkpoints in REAL_MODEL_DIR")
def test_trained_models_classify_every_sample(client):
    for sample in s2.CLASS_NAMES:
        body = client.post("/api/v1/compare", data={"sample": sample, "include_preview": "false"}).json()
        assert {r["predicted_class"] for r in body["results"]} == {sample}, body
