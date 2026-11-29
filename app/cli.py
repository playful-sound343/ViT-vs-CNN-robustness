"""Operational commands.

    python -m app.cli migrate   # apply Alembic migrations
    python -m app.cli seed      # load reference data and results/*.csv (idempotent)
    python -m app.cli init      # both
"""
import sys

from alembic import command
from alembic.config import Config

from app.config import ROOT, get_settings
from app.db import get_sessionmaker
from app.seed import seed_all


def migrate() -> None:
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")


def seed() -> None:
    with get_sessionmaker()() as session:
        report = seed_all(session, get_settings().results_dir)
    print(f"Seeded {report.conditions} conditions, {report.seed_results} per-seed results, "
          f"{report.statistical_tests} statistical tests")


def main(argv: list[str]) -> None:
    commands = {"migrate": [migrate], "seed": [seed], "init": [migrate, seed]}
    if len(argv) != 1 or argv[0] not in commands:
        sys.exit(__doc__)
    for fn in commands[argv[0]]:
        fn()


if __name__ == "__main__":
    main(sys.argv[1:])
