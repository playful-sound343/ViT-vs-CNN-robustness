"""Read-only access to the study's results. Aggregation happens in SQL views (see migration 0001)."""
from typing import Annotated, Literal

from fastapi import APIRouter, Query
from sqlalchemy import select, text

from app.deps import SessionDep
from app.models import Architecture, Condition, SeedResult, StatisticalTest
from app.schemas import ConditionOut, KindScoreboard, SeedResultOut, StatisticsRow, SummaryRow, WinnerRow
from robustness import sentinel2 as s2

router = APIRouter(prefix="/api/v1/experiments", tags=["experiments"])

Kind = Literal["clean", "band_dropout", "band_group", "sensor_noise", "haze"]


@router.get("/conditions", response_model=list[ConditionOut], summary="The 29 evaluated conditions")
def conditions(session: SessionDep, kind: Kind | None = None) -> list[ConditionOut]:
    stmt = select(Condition).order_by(Condition.kind, Condition.parameter, Condition.slug)
    if kind:
        stmt = stmt.where(Condition.kind == kind)
    return [ConditionOut(slug=c.slug, kind=c.kind, label=c.label,
                         parameter=float(c.parameter) if c.parameter is not None else None,
                         bands=[s2.BAND_NAMES[i] for i in c.band_indices] if c.band_indices else None)
            for c in session.scalars(stmt)]


@router.get("/results", response_model=list[SeedResultOut], summary="Raw per-seed accuracy")
def results(session: SessionDep, condition: str | None = None, architecture: str | None = None,
            seed: int | None = None) -> list[SeedResultOut]:
    stmt = (select(Condition.slug, Architecture.name, SeedResult.seed, SeedResult.accuracy)
            .join(Condition, Condition.id == SeedResult.condition_id)
            .join(Architecture, Architecture.id == SeedResult.architecture_id)
            .order_by(Condition.slug, Architecture.name, SeedResult.seed))
    if condition:
        stmt = stmt.where(Condition.slug == condition)
    if architecture:
        stmt = stmt.where(Architecture.name == architecture)
    if seed is not None:
        stmt = stmt.where(SeedResult.seed == seed)
    return [SeedResultOut(condition=c, architecture=a, seed=s, accuracy_pct=round(float(acc) * 100, 4))
            for c, a, s, acc in session.execute(stmt)]


@router.get("/summary", response_model=list[SummaryRow],
            summary="Mean, std, range and drop from clean per architecture and condition")
def summary(session: SessionDep, kind: Kind | None = None) -> list[SummaryRow]:
    rows = session.execute(text("""
        SELECT * FROM v_condition_summary
        WHERE CAST(:kind AS text) IS NULL OR kind = :kind
        ORDER BY kind, parameter NULLS FIRST, condition, architecture
    """), {"kind": kind}).mappings()
    return [SummaryRow(**r) for r in rows]


@router.get("/statistics", response_model=list[StatisticsRow],
            summary="Paired t-tests with Benjamini-Hochberg correction, most significant first")
def statistics(session: SessionDep, significant_only: bool = False,
               kind: Kind | None = None) -> list[StatisticsRow]:
    stmt = (select(StatisticalTest, Condition).join(Condition, Condition.id == StatisticalTest.condition_id)
            .order_by(StatisticalTest.p_value))
    if significant_only:
        stmt = stmt.where(StatisticalTest.significant)
    if kind:
        stmt = stmt.where(Condition.kind == kind)
    return [StatisticsRow(
        condition=c.slug, kind=c.kind, label=c.label,
        cnn_mean_pct=float(t.cnn_mean_pct), cnn_ci=(float(t.cnn_ci_low_pct), float(t.cnn_ci_high_pct)),
        vit_mean_pct=float(t.vit_mean_pct), vit_ci=(float(t.vit_ci_low_pct), float(t.vit_ci_high_pct)),
        cohen_d=float(t.cohen_d), effect_size=t.effect_size, p_value=float(t.p_value),
        p_value_bh=float(t.p_value_bh), significant=t.significant,
    ) for t, c in session.execute(stmt)]


@router.get("/winners", response_model=list[WinnerRow],
            summary="Best architecture per condition, ranked with SQL window functions")
def winners(session: SessionDep, kind: Kind | None = None,
            significant_only: Annotated[bool, Query(description="Only FDR-significant wins")] = False) -> list[WinnerRow]:
    rows = session.execute(text("""
        SELECT * FROM v_condition_winners
        WHERE (CAST(:kind AS text) IS NULL OR kind = :kind)
          AND (NOT :sig OR significant)
        ORDER BY kind, parameter NULLS FIRST, condition
    """), {"kind": kind, "sig": significant_only}).mappings()
    return [WinnerRow(**r) for r in rows]


@router.get("/scoreboard", response_model=list[KindScoreboard],
            summary="Wins per architecture for each kind of corruption")
def scoreboard(session: SessionDep) -> list[KindScoreboard]:
    rows = session.execute(text("""
        WITH per_winner AS (
            SELECT kind, winner, count(*)::int AS wins,
                   count(*) FILTER (WHERE significant)::int AS sig_wins
            FROM v_condition_winners
            GROUP BY kind, winner
        ), per_kind AS (
            SELECT kind, count(DISTINCT condition)::int AS conditions
            FROM v_condition_winners
            GROUP BY kind
        )
        SELECT k.kind, k.conditions,
               jsonb_object_agg(w.winner, w.wins) AS wins,
               jsonb_object_agg(w.winner, w.sig_wins) AS significant_wins
        FROM per_kind k
        JOIN per_winner w USING (kind)
        GROUP BY k.kind, k.conditions
        ORDER BY k.kind
    """)).mappings()
    return [KindScoreboard(**r) for r in rows]
