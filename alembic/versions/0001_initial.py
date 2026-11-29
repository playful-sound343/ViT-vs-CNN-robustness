"""Initial schema: reference data, experiment results, model registry, predictions, views.

Revision ID: 0001_initial
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.SmallInteger(), primary_key=True),
        sa.Column("slug", sa.String(50), nullable=False, unique=True),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("num_bands", sa.SmallInteger(), sa.CheckConstraint("num_bands > 0", name="ck_datasets_num_bands"), nullable=False),
        sa.Column("image_size", sa.SmallInteger(), nullable=False),
    )
    op.create_table(
        "bands",
        sa.Column("dataset_id", sa.SmallInteger(), sa.ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("idx", sa.SmallInteger(), primary_key=True),
        sa.Column("name", sa.String(10), nullable=False),
        sa.Column("wavelength_nm", sa.Integer(), nullable=False),
        sa.Column("snr", sa.Integer(), nullable=False),
        sa.Column("read_noise", sa.Numeric(8, 5), nullable=False),
        sa.UniqueConstraint("dataset_id", "name", name="uq_bands_dataset_name"),
    )
    op.create_table(
        "class_labels",
        sa.Column("dataset_id", sa.SmallInteger(), sa.ForeignKey("datasets.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("idx", sa.SmallInteger(), primary_key=True),
        sa.Column("name", sa.String(50), nullable=False),
        sa.UniqueConstraint("dataset_id", "name", name="uq_class_labels_dataset_name"),
    )
    op.create_table(
        "architectures",
        sa.Column("id", sa.SmallInteger(), primary_key=True),
        sa.Column("name", sa.String(50), nullable=False, unique=True),
        sa.Column("family", sa.String(10), nullable=False),
        sa.Column("timm_name", sa.String(100), nullable=False),
        sa.CheckConstraint("family IN ('cnn', 'vit')", name="ck_architectures_family"),
    )
    op.create_table(
        "ml_models",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("slug", sa.String(50), nullable=False, unique=True),
        sa.Column("architecture_id", sa.SmallInteger(), sa.ForeignKey("architectures.id"), nullable=False),
        sa.Column("dataset_id", sa.SmallInteger(), sa.ForeignKey("datasets.id"), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("checkpoint_file", sa.String(255), nullable=False),
        sa.Column("checkpoint_sha256", sa.String(64), nullable=False),
        sa.Column("params_count", sa.Integer(), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("registered_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "conditions",
        sa.Column("id", sa.SmallInteger(), primary_key=True),
        sa.Column("slug", sa.String(50), nullable=False, unique=True),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("label", sa.String(100), nullable=False),
        sa.Column("parameter", sa.Numeric(8, 4)),
        sa.Column("band_indices", postgresql.ARRAY(sa.SmallInteger())),
        sa.CheckConstraint("kind IN ('clean', 'band_dropout', 'band_group', 'sensor_noise', 'haze')", name="ck_conditions_kind"),
    )
    op.create_table(
        "seed_results",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("architecture_id", sa.SmallInteger(), sa.ForeignKey("architectures.id"), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("condition_id", sa.SmallInteger(), sa.ForeignKey("conditions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("accuracy", sa.Numeric(8, 6), nullable=False),
        sa.UniqueConstraint("architecture_id", "seed", "condition_id", name="uq_seed_results_run"),
        sa.CheckConstraint("accuracy >= 0 AND accuracy <= 1", name="ck_seed_results_accuracy"),
    )
    op.create_index("ix_seed_results_condition_id", "seed_results", ["condition_id"])
    op.create_table(
        "statistical_tests",
        sa.Column("condition_id", sa.SmallInteger(), sa.ForeignKey("conditions.id", ondelete="CASCADE"), primary_key=True),
        *[sa.Column(c, sa.Numeric(9, 5), nullable=False) for c in (
            "cnn_mean_pct", "cnn_ci_low_pct", "cnn_ci_high_pct", "vit_mean_pct", "vit_ci_low_pct", "vit_ci_high_pct")],
        sa.Column("cohen_d", sa.Numeric(10, 5), nullable=False),
        sa.Column("effect_size", sa.String(20), nullable=False),
        sa.Column("p_value", sa.Numeric(12, 10), nullable=False),
        sa.Column("p_value_bh", sa.Numeric(12, 10), nullable=False),
        sa.Column("significant", sa.Boolean(), nullable=False),
        sa.Column("imported_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("p_value BETWEEN 0 AND 1 AND p_value_bh BETWEEN 0 AND 1", name="ck_statistical_tests_p"),
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("model_id", sa.Integer(), sa.ForeignKey("ml_models.id"), nullable=False),
        sa.Column("dataset_id", sa.SmallInteger(), sa.ForeignKey("datasets.id"), nullable=False),
        sa.Column("compare_group", sa.UUID()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("source", sa.String(255), nullable=False),
        sa.Column("image_sha256", sa.String(64), nullable=False),
        sa.Column("corruption", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("predicted_idx", sa.SmallInteger(), nullable=False),
        sa.Column("confidence", sa.Numeric(7, 6), nullable=False),
        sa.Column("top_k", postgresql.JSONB(), nullable=False),
        sa.Column("latency_ms", sa.Numeric(10, 3), nullable=False),
        sa.Column("true_idx", sa.SmallInteger()),
        sa.Column("labeled_at", sa.DateTime(timezone=True)),
        sa.Column("notes", sa.Text()),
        sa.ForeignKeyConstraint(["dataset_id", "predicted_idx"], ["class_labels.dataset_id", "class_labels.idx"],
                                name="fk_predictions_predicted_class"),
        sa.ForeignKeyConstraint(["dataset_id", "true_idx"], ["class_labels.dataset_id", "class_labels.idx"],
                                name="fk_predictions_true_class"),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_predictions_confidence"),
        sa.CheckConstraint("latency_ms >= 0", name="ck_predictions_latency"),
    )
    op.create_index("ix_predictions_model_created", "predictions", ["model_id", sa.text("created_at DESC")])
    op.create_index("ix_predictions_image_sha256", "predictions", ["image_sha256"])
    op.create_index("ix_predictions_compare_group", "predictions", ["compare_group"],
                    postgresql_where=sa.text("compare_group IS NOT NULL"))

    # Predictions are an audit log: only the ground-truth label and notes may change afterwards.
    op.execute("""
        CREATE FUNCTION predictions_guard() RETURNS trigger AS $$
        BEGIN
          IF (NEW.id, NEW.model_id, NEW.dataset_id, NEW.compare_group, NEW.created_at, NEW.source,
              NEW.image_sha256, NEW.corruption, NEW.predicted_idx, NEW.confidence, NEW.top_k, NEW.latency_ms)
             IS DISTINCT FROM
             (OLD.id, OLD.model_id, OLD.dataset_id, OLD.compare_group, OLD.created_at, OLD.source,
              OLD.image_sha256, OLD.corruption, OLD.predicted_idx, OLD.confidence, OLD.top_k, OLD.latency_ms) THEN
            RAISE EXCEPTION 'predictions are append-only; only true_idx and notes can change'
              USING ERRCODE = 'check_violation';
          END IF;
          IF NEW.true_idx IS DISTINCT FROM OLD.true_idx THEN
            NEW.labeled_at := CASE WHEN NEW.true_idx IS NULL THEN NULL ELSE now() END;
          END IF;
          RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
    """)
    op.execute("""
        CREATE TRIGGER predictions_guard BEFORE UPDATE ON predictions
        FOR EACH ROW EXECUTE FUNCTION predictions_guard();
    """)

    # Mean, spread and drop-from-clean per architecture and condition, straight from per-seed rows.
    op.execute("""
        CREATE VIEW v_condition_summary AS
        SELECT c.slug AS condition, c.kind, c.label, c.parameter,
               a.name AS architecture, a.family,
               count(*)::int AS n_seeds,
               round(avg(r.accuracy) * 100, 3) AS mean_pct,
               round(coalesce(stddev_samp(r.accuracy), 0) * 100, 3) AS std_pct,
               round(min(r.accuracy) * 100, 3) AS min_pct,
               round(max(r.accuracy) * 100, 3) AS max_pct,
               round((max(avg(r.accuracy)) FILTER (WHERE c.kind = 'clean') OVER (PARTITION BY a.id)
                      - avg(r.accuracy)) * 100, 3) AS drop_from_clean_pp
        FROM seed_results r
        JOIN conditions c ON c.id = r.condition_id
        JOIN architectures a ON a.id = r.architecture_id
        GROUP BY c.id, a.id;
    """)
    # Which architecture wins each condition, by how much, and whether it survives FDR correction.
    op.execute("""
        CREATE VIEW v_condition_winners AS
        SELECT ranked.condition, ranked.kind, ranked.label, ranked.parameter,
               ranked.architecture AS winner, ranked.mean_pct AS winner_mean_pct,
               ranked.runner_up, ranked.runner_up_mean_pct,
               round(ranked.mean_pct - ranked.runner_up_mean_pct, 3) AS margin_pp,
               t.p_value_bh, t.significant
        FROM (
            SELECT s.*,
                   rank() OVER w AS rnk,
                   lead(s.architecture) OVER w AS runner_up,
                   lead(s.mean_pct) OVER w AS runner_up_mean_pct
            FROM v_condition_summary s
            WINDOW w AS (PARTITION BY s.condition ORDER BY s.mean_pct DESC)
        ) ranked
        JOIN conditions c ON c.slug = ranked.condition
        LEFT JOIN statistical_tests t ON t.condition_id = c.id
        WHERE ranked.rnk = 1;
    """)
    # Live serving statistics per deployed model.
    op.execute("""
        CREATE VIEW v_model_usage AS
        SELECT m.slug AS model, a.name AS architecture, m.seed, m.is_active,
               count(p.id)::int AS predictions,
               count(p.true_idx)::int AS labeled,
               round(avg((p.predicted_idx = p.true_idx)::int) FILTER (WHERE p.true_idx IS NOT NULL) * 100, 2)
                 AS live_accuracy_pct,
               round(avg(p.confidence) * 100, 2) AS mean_confidence_pct,
               round(avg(p.latency_ms), 2) AS mean_latency_ms,
               round((percentile_cont(0.95) WITHIN GROUP (ORDER BY p.latency_ms))::numeric, 2) AS p95_latency_ms,
               max(p.created_at) AS last_prediction_at
        FROM ml_models m
        JOIN architectures a ON a.id = m.architecture_id
        LEFT JOIN predictions p ON p.model_id = m.id
        GROUP BY m.id, a.name;
    """)
    # Confusion counts over predictions that have a ground-truth label.
    op.execute("""
        CREATE VIEW v_confusion AS
        SELECT m.slug AS model, t.name AS true_class, pc.name AS predicted_class, count(*)::int AS n
        FROM predictions p
        JOIN ml_models m ON m.id = p.model_id
        JOIN class_labels t ON t.dataset_id = p.dataset_id AND t.idx = p.true_idx
        JOIN class_labels pc ON pc.dataset_id = p.dataset_id AND pc.idx = p.predicted_idx
        GROUP BY m.slug, t.name, pc.name;
    """)


def downgrade() -> None:
    for view in ("v_confusion", "v_model_usage", "v_condition_winners", "v_condition_summary"):
        op.execute(f"DROP VIEW IF EXISTS {view}")
    op.execute("DROP TRIGGER IF EXISTS predictions_guard ON predictions")
    op.execute("DROP FUNCTION IF EXISTS predictions_guard()")
    for table in ("predictions", "statistical_tests", "seed_results", "conditions", "ml_models",
                  "architectures", "class_labels", "bands", "datasets"):
        op.drop_table(table)
