"""API tests run against a real PostgreSQL database (views, triggers and JSONB are Postgres features).

Start one with `docker compose up -d db`. The suite creates and drops its own database, and uses
randomly initialised checkpoints unless REAL_MODEL_DIR points at trained ones.
"""
import os
from pathlib import Path

import pytest
import torch
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from robustness import sentinel2 as s2

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://robustness:robustness@localhost:5433/robustness_test")
ADMIN_KEY = "test-admin-key"
ROOT = Path(__file__).resolve().parent.parent


def _recreate_database(url: str) -> None:
    target = make_url(url)
    admin = create_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{target.database}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "{target.database}"'))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"PostgreSQL not reachable at {target.render_as_string(hide_password=True)}: {exc}")
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory) -> Path:
    real = os.environ.get("REAL_MODEL_DIR")
    if real:
        return Path(real)
    from app.inference import checkpoint_name

    path = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    for arch in s2.ARCHITECTURES:
        torch.save(s2.build_model(arch).state_dict(), path / checkpoint_name(arch, 42))
    return path


@pytest.fixture(scope="session")
def client(model_dir):
    _recreate_database(TEST_DATABASE_URL)
    os.environ.update({
        "DATABASE_URL": TEST_DATABASE_URL,
        "MODEL_DIR": str(model_dir),
        "MODEL_SEEDS": "42",
        "ADMIN_API_KEY": ADMIN_KEY,
        "MODEL_BASE_URL": "",
    })
    from app.config import get_settings
    from app.db import get_engine, get_sessionmaker

    get_settings.cache_clear()
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()

    from fastapi.testclient import TestClient

    from app.cli import migrate, seed
    from app.main import create_app

    migrate()
    seed()
    with TestClient(create_app()) as c:
        yield c
    get_engine().dispose()


@pytest.fixture(scope="session")
def engine(client):
    from app.db import get_engine

    return get_engine()


@pytest.fixture
def admin_headers() -> dict[str, str]:
    return {"X-API-Key": ADMIN_KEY}


@pytest.fixture(scope="session")
def forest_tif() -> bytes:
    return (ROOT / "samples" / "Forest.tif").read_bytes()
