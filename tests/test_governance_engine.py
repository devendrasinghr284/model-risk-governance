"""Automated unit, parity, and integration tests for model-risk-governance."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sqlite3

import pytest

from src.governance_engine import (
    BASELINE_COHORT_ID,
    COHORT_ORDER,
    FEATURE_NAMES,
    HAS_SCI_STACK,
    GovernanceThresholds,
    _chi2_survival_prob,
    compute_distribution_shift,
    compute_hosmer_lemeshow,
    compute_ks_statistic,
    evaluate_governance_tier,
    main,
    render_ascii_dashboard,
    run_governance_pipeline,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
SQL_MART_PATH = REPO_ROOT / "sql" / "model_monitoring_mart.sql"


def _parse_sql_marts(sql_path: Path) -> dict[str, str]:
    """Split sql/model_monitoring_mart.sql into named ANSI SQL queries."""
    text = sql_path.read_text(encoding="utf-8")
    marts: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in text.splitlines():
        if line.startswith("-- MART_QUERY:"):
            if current_name is not None:
                marts[current_name] = "\n".join(buffer).strip().rstrip(";")
            current_name = line.split(":", 1)[1].strip()
            buffer = []
        elif current_name is not None:
            buffer.append(line)

    if current_name is not None:
        marts[current_name] = "\n".join(buffer).strip().rstrip(";")
    return marts


def test_determinism_and_seed_sensitivity(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    res_a = run_governance_pipeline(seed=42, output_dir=dir_a)
    res_b = run_governance_pipeline(seed=42, output_dir=dir_b)
    res_other = run_governance_pipeline(seed=99, output_dir=None)

    assert res_a.records == res_b.records
    assert res_a.scorecard_rows == res_b.scorecard_rows
    assert (dir_a / "governance_audit_pack.json").read_text(encoding="utf-8") == (
        dir_b / "governance_audit_pack.json"
    ).read_text(encoding="utf-8")
    assert (dir_a / "monitoring_scorecard.csv").read_text(encoding="utf-8") == (
        dir_b / "monitoring_scorecard.csv"
    ).read_text(encoding="utf-8")

    assert res_a.records[0].bureau_score != res_other.records[0].bureau_score or (
        res_a.records[0].predicted_pd != res_other.records[0].predicted_pd
    )


def test_psi_and_csi_non_negativity_and_identity() -> None:
    base = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.50] * 20
    assert compute_distribution_shift(base, base) == pytest.approx(0.0, abs=1e-12)

    # Extreme disjoint shift should stay finite and strictly positive.
    extreme_shift = [0.85, 0.90, 0.95, 0.99] * 50
    psi_extreme = compute_distribution_shift(base, extreme_shift)
    assert psi_extreme > 0.25

    # Low-cardinality discrete counts (e.g., delinq_12m_cnt) remain non-negative.
    disc_base = [0] * 75 + [1] * 18 + [2] * 5 + [3] * 2
    disc_curr = [0] * 40 + [1] * 30 + [2] * 20 + [3] * 10
    csi_disc = compute_distribution_shift(disc_base, disc_curr)
    assert csi_disc > 0.0

    result = run_governance_pipeline(seed=42, output_dir=None)
    for row in result.scorecard_rows:
        assert row.psi >= 0.0
        assert row.max_csi >= 0.0
    for feat_row in result.feature_drift_rows:
        assert feat_row.csi >= 0.0


def test_discrimination_calibration_and_chi2_bounds() -> None:
    # Textbook chi-square critical values for df=8.
    assert _chi2_survival_prob(15.507313, 8) == pytest.approx(0.05, abs=1e-6)
    assert _chi2_survival_prob(20.090235, 8) == pytest.approx(0.01, abs=1e-6)
    assert _chi2_survival_prob(0.0, 8) == 1.0

    # KS bounds on clear separation vs random tie.
    assert compute_ks_statistic([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert 0.0 <= compute_ks_statistic([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) <= 1.0

    result = run_governance_pipeline(seed=42, output_dir=None)
    for row in result.scorecard_rows:
        assert 0.5 <= row.auc_roc <= 1.0
        assert row.gini == pytest.approx(2.0 * row.auc_roc - 1.0, abs=1e-5)
        assert -1.0 <= row.gini <= 1.0
        assert 0.0 <= row.ks_stat <= 1.0
        assert 0.0 <= row.brier_score <= 1.0
        assert row.hl_statistic >= 0.0
        assert 0.0 <= row.hl_pvalue <= 1.0


def test_hosmer_lemeshow_calibration_buckets() -> None:
    result = run_governance_pipeline(seed=42, output_dir=None)
    cohort_summaries = {r.cohort_id: r for r in result.scorecard_rows if r.scope_type == "COHORT"}

    for cohort_id in COHORT_ORDER:
        buckets = [
            b for b in result.calibration_buckets if b.scope_type == "COHORT" and b.scope_name == cohort_id
        ]
        assert len(buckets) == 10
        assert [b.decile for b in buckets] == list(range(1, 11))

        summary = cohort_summaries[cohort_id]
        assert sum(b.account_count for b in buckets) == summary.matured_count
        total_defaults = sum(b.observed_defaults for b in buckets)
        assert total_defaults / summary.matured_count == pytest.approx(summary.observed_default_rate, abs=1e-6)
        assert sum(b.hl_chi2_contrib for b in buckets) == pytest.approx(summary.hl_statistic, abs=1e-3)

        for bucket in buckets:
            assert 0.0 <= bucket.min_pd <= bucket.avg_predicted_pd <= bucket.max_pd <= 1.0
            assert 0.0 <= bucket.observed_default_rate <= 1.0
            assert bucket.hl_chi2_contrib >= 0.0

    # Small synthetic HL check (< 10 observations).
    h_stat, df, p_val, small_buckets = compute_hosmer_lemeshow(
        y_true=[0, 0, 1, 0, 1],
        y_prob=[0.05, 0.10, 0.60, 0.20, 0.80],
        scope_type="TEST",
        scope_name="SMALL",
        num_groups=10,
    )
    assert len(small_buckets) == 5
    assert df == 3
    assert h_stat >= 0.0
    assert 0.0 <= p_val <= 1.0


def test_override_checks_and_unmatured_handling() -> None:
    result = run_governance_pipeline(seed=42, output_dir=None)
    unmatured = [r for r in result.records if r.vintage_matured == 0]
    assert len(unmatured) == 300
    assert all(r.cohort_id == "2026Q3" and r.actual_default is None for r in unmatured)

    for row in result.scorecard_rows:
        assert 0.0 <= row.high_risk_upgrade_rate <= row.override_rate <= 1.0
        if row.scope_type == "COHORT" and row.cohort_id == "2026Q3":
            assert row.scored_count == 1500
            assert row.matured_count == 1200

    assert sum(item["account_count"] for item in result.override_summary_rows) == len(result.records)


def test_deterministic_rag_tiering_and_custom_thresholds(tmp_path: Path) -> None:
    thresholds = GovernanceThresholds()
    result = run_governance_pipeline(seed=42, output_dir=None, thresholds=thresholds)
    cohort_tiers = {r.cohort_id: r.overall_status for r in result.scorecard_rows if r.scope_type == "COHORT"}

    assert cohort_tiers[BASELINE_COHORT_ID] == "GREEN"
    assert cohort_tiers["2026Q1"] == "GREEN"
    assert cohort_tiers["2026Q2"] == "AMBER"
    assert cohort_tiers["2026Q3"] == "RED"

    # Boundary unit checks on worst-of RAG rollup.
    green_tier, green_breaches, _ = evaluate_governance_tier(
        cohort_role="CURRENT",
        psi=0.099,
        max_csi=0.099,
        auc_roc=0.75,
        gini_drop=0.02,
        ks_stat=0.35,
        hl_pvalue=0.20,
        pd_odr_abs_gap_bps=25.0,
        override_rate=0.04,
        high_risk_upgrade_rate=0.01,
        thresholds=thresholds,
    )
    assert green_tier == "GREEN"
    assert green_breaches == []

    amber_tier, amber_breaches, _ = evaluate_governance_tier(
        cohort_role="CURRENT",
        psi=0.10,
        max_csi=0.05,
        auc_roc=0.75,
        gini_drop=0.01,
        ks_stat=0.35,
        hl_pvalue=0.20,
        pd_odr_abs_gap_bps=25.0,
        override_rate=0.04,
        high_risk_upgrade_rate=0.01,
        thresholds=thresholds,
    )
    assert amber_tier == "AMBER"
    assert len(amber_breaches) == 1

    red_tier, red_breaches, _ = evaluate_governance_tier(
        cohort_role="CURRENT",
        psi=0.05,
        max_csi=0.05,
        auc_roc=0.75,
        gini_drop=0.01,
        ks_stat=0.35,
        hl_pvalue=0.20,
        pd_odr_abs_gap_bps=25.0,
        override_rate=0.04,
        high_risk_upgrade_rate=0.031,
        thresholds=thresholds,
    )
    assert red_tier == "RED"
    assert any("HighRisk_Upgrade_Rate" in b for b in red_breaches)

    # Custom JSON thresholds override.
    cfg_path = tmp_path / "strict_thresholds.json"
    cfg_path.write_text(json.dumps({"psi_red": 0.001}), encoding="utf-8")
    loaded = GovernanceThresholds.from_json(cfg_path)
    strict_res = run_governance_pipeline(seed=42, output_dir=None, thresholds=loaded)
    strict_q1 = next(r for r in strict_res.scorecard_rows if r.scope_type == "COHORT" and r.cohort_id == "2026Q1")
    assert strict_q1.overall_status == "RED"


@pytest.mark.skipif(not HAS_SCI_STACK, reason="Scientific stack not installed in current interpreter")
def test_pure_python_and_sci_stack_parity() -> None:
    sci_res = run_governance_pipeline(seed=42, output_dir=None, pure_python=False)
    py_res = run_governance_pipeline(seed=42, output_dir=None, pure_python=True)

    assert sci_res.backend == "numpy-pandas-sklearn"
    assert py_res.backend == "pure-python"
    assert len(sci_res.scorecard_rows) == len(py_res.scorecard_rows)

    for left, right in zip(sci_res.scorecard_rows, py_res.scorecard_rows):
        assert left.overall_status == right.overall_status
        assert left.psi == pytest.approx(right.psi, abs=1e-9)
        assert left.max_csi == pytest.approx(right.max_csi, abs=1e-9)
        assert left.auc_roc == pytest.approx(right.auc_roc, abs=1e-9)
        assert left.gini == pytest.approx(right.gini, abs=1e-9)
        assert left.ks_stat == pytest.approx(right.ks_stat, abs=1e-9)
        assert left.brier_score == pytest.approx(right.brier_score, abs=1e-9)
        assert left.hl_statistic == pytest.approx(right.hl_statistic, abs=1e-6)
        assert left.hl_pvalue == pytest.approx(right.hl_pvalue, abs=1e-6)
        assert left.override_rate == pytest.approx(right.override_rate, abs=1e-9)


def test_sql_mart_parity_with_sqlite(tmp_path: Path) -> None:
    result = run_governance_pipeline(seed=42, output_dir=tmp_path)
    marts = _parse_sql_marts(SQL_MART_PATH)
    assert set(marts.keys()) == {
        "cohort_monitoring_summary",
        "feature_distribution_shift",
        "calibration_decile_buckets",
        "override_outcomes_summary",
    }

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE model_scoring_events (
            account_id TEXT PRIMARY KEY,
            cohort_id TEXT NOT NULL,
            cohort_role TEXT NOT NULL,
            scoring_date TEXT NOT NULL,
            segment TEXT NOT NULL,
            bureau_score INTEGER NOT NULL,
            dti_foir REAL NOT NULL,
            ltv_ratio REAL NOT NULL,
            utilization_pct REAL NOT NULL,
            delinq_12m_cnt INTEGER NOT NULL,
            exposure_amount REAL NOT NULL,
            score_logit REAL NOT NULL,
            predicted_pd REAL NOT NULL,
            scorecard_band TEXT NOT NULL,
            model_decision TEXT NOT NULL,
            override_flag INTEGER NOT NULL,
            final_decision TEXT NOT NULL,
            override_direction TEXT NOT NULL,
            override_reason_code TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE vintage_outcomes (
            account_id TEXT PRIMARY KEY,
            vintage_matured INTEGER NOT NULL,
            actual_default INTEGER
        );
        """
    )

    with (tmp_path / "scored_cohorts.csv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        event_rows = []
        outcome_rows = []
        for row in reader:
            event_rows.append(
                (
                    row["account_id"],
                    row["cohort_id"],
                    row["cohort_role"],
                    row["scoring_date"],
                    row["segment"],
                    int(row["bureau_score"]),
                    float(row["dti_foir"]),
                    float(row["ltv_ratio"]),
                    float(row["utilization_pct"]),
                    int(row["delinq_12m_cnt"]),
                    float(row["exposure_amount"]),
                    float(row["score_logit"]),
                    float(row["predicted_pd"]),
                    row["scorecard_band"],
                    row["model_decision"],
                    int(row["override_flag"]),
                    row["final_decision"],
                    row["override_direction"],
                    row["override_reason_code"],
                )
            )
            outcome_rows.append(
                (
                    row["account_id"],
                    int(row["vintage_matured"]),
                    None if row["actual_default"] == "" else int(float(row["actual_default"])),
                )
            )

    conn.executemany(
        "INSERT INTO model_scoring_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
        event_rows,
    )
    conn.executemany("INSERT INTO vintage_outcomes VALUES (?, ?, ?);", outcome_rows)

    # 1. Verify cohort_monitoring_summary parity.
    sql_cohorts = {r["cohort_id"]: dict(r) for r in conn.execute(marts["cohort_monitoring_summary"]).fetchall()}
    py_cohorts = {r.cohort_id: r for r in result.scorecard_rows if r.scope_type == "COHORT"}
    assert set(sql_cohorts.keys()) == set(py_cohorts.keys())
    for cid, py_row in py_cohorts.items():
        sql_row = sql_cohorts[cid]
        assert sql_row["scored_count"] == py_row.scored_count
        assert sql_row["matured_count"] == py_row.matured_count
        assert sql_row["total_exposure"] == pytest.approx(py_row.total_exposure, abs=0.05)
        assert sql_row["matured_avg_predicted_pd"] == pytest.approx(py_row.avg_predicted_pd, abs=1e-6)
        assert sql_row["observed_default_rate"] == pytest.approx(py_row.observed_default_rate, abs=1e-6)
        assert sql_row["brier_score"] == pytest.approx(py_row.brier_score, abs=1e-6)
        assert sql_row["override_count"] == py_row.override_count
        assert sql_row["override_rate"] == pytest.approx(py_row.override_rate, abs=1e-6)
        assert sql_row["high_risk_upgrade_count"] == py_row.high_risk_upgrade_count

    # 2. Verify feature_distribution_shift coverage across all 5 features and 4 cohorts.
    sql_feat_rows = [dict(r) for r in conn.execute(marts["feature_distribution_shift"]).fetchall()]
    assert {r["feature_name"] for r in sql_feat_rows} == set(FEATURE_NAMES)
    assert {r["cohort_id"] for r in sql_feat_rows} == set(COHORT_ORDER)

    # 3. Verify calibration_decile_buckets parity (40 buckets across 4 cohorts x 10 deciles).
    sql_cal = [dict(r) for r in conn.execute(marts["calibration_decile_buckets"]).fetchall()]
    py_cal = [b for b in result.calibration_buckets if b.scope_type == "COHORT"]
    assert len(sql_cal) == len(py_cal) == 40
    for s_b, p_b in zip(sql_cal, py_cal):
        assert s_b["cohort_id"] == p_b.scope_name
        assert s_b["decile"] == p_b.decile
        assert s_b["account_count"] == p_b.account_count
        assert s_b["observed_defaults"] == p_b.observed_defaults
        assert s_b["avg_predicted_pd"] == pytest.approx(p_b.avg_predicted_pd, abs=1e-6)

    # 4. Verify override_outcomes_summary parity.
    sql_ovr = [dict(r) for r in conn.execute(marts["override_outcomes_summary"]).fetchall()]
    assert len(sql_ovr) == len(result.override_summary_rows)
    for s_o, p_o in zip(sql_ovr, result.override_summary_rows):
        assert s_o["cohort_id"] == p_o["cohort_id"]
        assert s_o["override_reason_code"] == p_o["override_reason_code"]
        assert s_o["account_count"] == p_o["account_count"]
        assert s_o["matured_defaults"] == p_o["matured_defaults"]
    conn.close()


def test_cli_and_audit_pack_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--seed", "42", "--output-dir", str(tmp_path)])
    assert exit_code == 0

    captured = capsys.readouterr().out
    assert "MODEL MONITORING & RISK GOVERNANCE SCORECARD" in captured
    assert captured.isascii()

    expected_files = (
        "scored_cohorts.csv",
        "monitoring_scorecard.csv",
        "feature_drift_csi.csv",
        "calibration_buckets.csv",
        "override_exception_summary.csv",
        "governance_audit_pack.json",
    )
    for fname in expected_files:
        target = tmp_path / fname
        assert target.exists() and target.stat().st_size > 0

    payload = json.loads((tmp_path / "governance_audit_pack.json").read_text(encoding="utf-8"))
    assert payload["metadata"]["seed"] == 42
    assert payload["metadata"]["overall_portfolio_status"] == "RED"
    assert len(payload["cohort_scorecard"]) == 4

    # Verify ASCII renderer works directly on pure-Python result too.
    ascii_text = render_ascii_dashboard(run_governance_pipeline(seed=42, output_dir=None, pure_python=True))
    assert ascii_text.isascii()
