"""Model Monitoring & Risk Governance Engine.

Deterministic, reproducible credit/behavioral scorecard monitoring and governance
pipeline covering:
  1. Synthetic baseline vs. current scoring cohorts with vintage default outcomes
  2. Population Stability Index (PSI) and feature-level Characteristic Stability Index (CSI)
  3. Discrimination metrics: AUC-ROC, Gini coefficient, and Kolmogorov-Smirnov (KS)
  4. Calibration metrics: Brier score and Hosmer-Lemeshow-style decile buckets
  5. Credit decision override & high-risk exception rate checks
  6. Configurable GREEN / AMBER / RED governance thresholds and JSON/CSV audit packs

Supports numpy/pandas/scikit-learn execution as well as a numerically equivalent
pure-Python standard library fallback (--pure-python).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any, Literal, Sequence

try:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import brier_score_loss, roc_auc_score

    HAS_SCI_STACK = True
except ImportError:  # pragma: no cover - exercised in pure-Python fallback runs
    np = None  # type: ignore[assignment]
    pd = None  # type: ignore[assignment]
    brier_score_loss = None  # type: ignore[assignment]
    roc_auc_score = None  # type: ignore[assignment]
    HAS_SCI_STACK = False


RagStatus = Literal["GREEN", "AMBER", "RED"]

AS_OF_DATE = "2026-12-31"
DEFAULT_SEED = 42
BASELINE_COHORT_ID = "2025H1"
COHORT_ORDER: tuple[str, ...] = ("2025H1", "2026Q1", "2026Q2", "2026Q3")
SEGMENTS: tuple[str, ...] = ("Retail_Unsecured", "Retail_Secured", "SME_WorkingCap")
FEATURE_NAMES: tuple[str, ...] = (
    "bureau_score",
    "dti_foir",
    "ltv_ratio",
    "utilization_pct",
    "delinq_12m_cnt",
)

EPSILON = 1e-6
RAG_RANK: dict[RagStatus, int] = {"GREEN": 0, "AMBER": 1, "RED": 2}

DECISION_APPROVE_PD_MAX = 0.05
DECISION_REFER_PD_MAX = 0.14


@dataclass(frozen=True)
class GovernanceThresholds:
    """Configurable GREEN / AMBER / RED model governance thresholds."""

    psi_amber: float = 0.10
    psi_red: float = 0.25
    csi_amber: float = 0.10
    csi_red: float = 0.25
    auc_amber_min: float = 0.73
    auc_red_min: float = 0.68
    gini_drop_amber: float = 0.04
    gini_drop_red: float = 0.08
    ks_amber_min: float = 0.32
    ks_red_min: float = 0.25
    hl_pvalue_amber: float = 0.05
    hl_pvalue_red: float = 0.01
    pd_odr_gap_amber_bps: float = 100.0
    pd_odr_gap_red_bps: float = 200.0
    override_rate_amber: float = 0.05
    override_rate_red: float = 0.10
    high_risk_upgrade_rate_amber: float = 0.015
    high_risk_upgrade_rate_red: float = 0.030

    @classmethod
    def from_json(cls, path: Path) -> "GovernanceThresholds":
        """Load thresholds from a JSON file, merging over defaults."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        valid_fields = {f_name: payload[f_name] for f_name in cls.__dataclass_fields__ if f_name in payload}
        return cls(**valid_fields)


@dataclass(frozen=True)
class CohortRegime:
    """Synthetic data generation parameters for a scoring cohort."""

    cohort_id: str
    cohort_role: Literal["BASELINE", "CURRENT"]
    n_per_segment: int
    start_date: str
    end_date_days: int
    matured_ratio: float
    bureau_shift: float
    dti_shift: float
    ltv_shift: float
    util_shift: float
    delinq_rate_mult: float
    latent_logit_shift: float
    latent_logit_scale: float
    unmodeled_noise_std: float
    refer_override_prob: float
    decline_upgrade_prob: float
    conservative_downgrade_prob: float
    override_adverse_logit: float


COHORT_REGIMES: tuple[CohortRegime, ...] = (
    CohortRegime(
        cohort_id="2025H1",
        cohort_role="BASELINE",
        n_per_segment=1000,
        start_date="2025-01-05",
        end_date_days=165,
        matured_ratio=1.00,
        bureau_shift=0.0,
        dti_shift=0.0,
        ltv_shift=0.0,
        util_shift=0.0,
        delinq_rate_mult=1.00,
        latent_logit_shift=0.0,
        latent_logit_scale=1.00,
        unmodeled_noise_std=0.0,
        refer_override_prob=0.085,
        decline_upgrade_prob=0.015,
        conservative_downgrade_prob=0.008,
        override_adverse_logit=0.0,
    ),
    CohortRegime(
        cohort_id="2026Q1",
        cohort_role="CURRENT",
        n_per_segment=500,
        start_date="2026-01-04",
        end_date_days=82,
        matured_ratio=1.00,
        bureau_shift=-2.0,
        dti_shift=0.004,
        ltv_shift=0.004,
        util_shift=0.008,
        delinq_rate_mult=1.02,
        latent_logit_shift=0.01,
        latent_logit_scale=1.00,
        unmodeled_noise_std=0.08,
        refer_override_prob=0.095,
        decline_upgrade_prob=0.020,
        conservative_downgrade_prob=0.008,
        override_adverse_logit=0.02,
    ),
    CohortRegime(
        cohort_id="2026Q2",
        cohort_role="CURRENT",
        n_per_segment=500,
        start_date="2026-04-03",
        end_date_days=85,
        matured_ratio=1.00,
        bureau_shift=-18.0,
        dti_shift=0.042,
        ltv_shift=0.020,
        util_shift=0.050,
        delinq_rate_mult=1.15,
        latent_logit_shift=0.11,
        latent_logit_scale=0.96,
        unmodeled_noise_std=0.28,
        refer_override_prob=0.175,
        decline_upgrade_prob=0.055,
        conservative_downgrade_prob=0.012,
        override_adverse_logit=0.18,
    ),
    CohortRegime(
        cohort_id="2026Q3",
        cohort_role="CURRENT",
        n_per_segment=500,
        start_date="2026-07-02",
        end_date_days=88,
        matured_ratio=0.80,
        bureau_shift=-36.0,
        dti_shift=0.085,
        ltv_shift=0.040,
        util_shift=0.120,
        delinq_rate_mult=1.38,
        latent_logit_shift=0.18,
        latent_logit_scale=0.45,
        unmodeled_noise_std=1.10,
        refer_override_prob=0.240,
        decline_upgrade_prob=0.125,
        conservative_downgrade_prob=0.018,
        override_adverse_logit=0.55,
    ),
)


@dataclass(frozen=True)
class SegmentProfile:
    """Segment baseline priors and exposure scaling."""

    segment: str
    bureau_mean: float
    bureau_std: float
    dti_mean: float
    dti_std: float
    ltv_mean: float
    ltv_std: float
    util_mean: float
    util_std: float
    delinq_lambda: float
    logit_intercept: float
    exposure_logmean: float
    exposure_logstd: float
    drift_vulnerability: float


SEGMENT_PROFILES: dict[str, SegmentProfile] = {
    "Retail_Unsecured": SegmentProfile(
        segment="Retail_Unsecured",
        bureau_mean=726.0,
        bureau_std=58.0,
        dti_mean=0.40,
        dti_std=0.12,
        ltv_mean=0.38,
        ltv_std=0.13,
        util_mean=0.46,
        util_std=0.18,
        delinq_lambda=0.34,
        logit_intercept=-3.05,
        exposure_logmean=12.4,
        exposure_logstd=0.55,
        drift_vulnerability=1.20,
    ),
    "Retail_Secured": SegmentProfile(
        segment="Retail_Secured",
        bureau_mean=744.0,
        bureau_std=52.0,
        dti_mean=0.36,
        dti_std=0.11,
        ltv_mean=0.68,
        ltv_std=0.12,
        util_mean=0.35,
        util_std=0.15,
        delinq_lambda=0.22,
        logit_intercept=-3.55,
        exposure_logmean=13.9,
        exposure_logstd=0.60,
        drift_vulnerability=0.65,
    ),
    "SME_WorkingCap": SegmentProfile(
        segment="SME_WorkingCap",
        bureau_mean=732.0,
        bureau_std=55.0,
        dti_mean=0.42,
        dti_std=0.12,
        ltv_mean=0.60,
        ltv_std=0.14,
        util_mean=0.48,
        util_std=0.17,
        delinq_lambda=0.30,
        logit_intercept=-3.15,
        exposure_logmean=14.6,
        exposure_logstd=0.65,
        drift_vulnerability=1.00,
    ),
}


@dataclass(frozen=True)
class ScorecardRow:
    """Single account-level scored cohort and vintage outcome record."""

    account_id: str
    cohort_id: str
    cohort_role: str
    scoring_date: str
    segment: str
    bureau_score: int
    dti_foir: float
    ltv_ratio: float
    utilization_pct: float
    delinq_12m_cnt: int
    exposure_amount: float
    score_logit: float
    predicted_pd: float
    scorecard_band: str
    model_decision: str
    override_flag: int
    final_decision: str
    override_direction: str
    override_reason_code: str
    vintage_matured: int
    actual_default: int | None


@dataclass(frozen=True)
class CalibrationBucket:
    """Hosmer-Lemeshow-style decile calibration bucket summary."""

    scope_type: str
    scope_name: str
    decile: int
    account_count: int
    observed_defaults: int
    expected_defaults: float
    avg_predicted_pd: float
    observed_default_rate: float
    min_pd: float
    max_pd: float
    hl_chi2_contrib: float


@dataclass(frozen=True)
class FeatureDriftRow:
    """Feature-level Characteristic Stability Index (CSI) summary."""

    cohort_id: str
    segment: str
    feature_name: str
    baseline_mean: float
    current_mean: float
    mean_shift: float
    csi: float
    csi_status: RagStatus


@dataclass(frozen=True)
class GovernanceSummaryRow:
    """Cohort or segment-level MRM governance scorecard row."""

    scope_type: str
    cohort_id: str
    segment: str
    cohort_role: str
    scored_count: int
    matured_count: int
    total_exposure: float
    psi: float
    max_csi: float
    max_csi_feature: str
    auc_roc: float
    gini: float
    gini_drop_vs_baseline: float
    ks_stat: float
    brier_score: float
    avg_predicted_pd: float
    observed_default_rate: float
    pd_odr_gap_bps: float
    hl_statistic: float
    hl_df: int
    hl_pvalue: float
    override_count: int
    override_rate: float
    high_risk_upgrade_count: int
    high_risk_upgrade_rate: float
    overridden_odr: float | None
    non_overridden_odr: float | None
    overall_status: RagStatus
    breached_controls: str
    governance_action: str


@dataclass
class GovernanceAuditResult:
    """Full structured output returned by run_governance_pipeline."""

    as_of_date: str
    seed: int
    backend: str
    thresholds: GovernanceThresholds
    records: list[ScorecardRow]
    scorecard_rows: list[GovernanceSummaryRow]
    feature_drift_rows: list[FeatureDriftRow]
    calibration_buckets: list[CalibrationBucket]
    override_summary_rows: list[dict[str, Any]]
    audit_pack: dict[str, Any]
    exported_files: dict[str, str] = field(default_factory=dict)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def _sample_poisson(rng: random.Random, lam: float) -> int:
    """Knuth Poisson sampler using an isolated Random instance."""
    threshold = math.exp(-lam)
    k = 0
    prod = 1.0
    while True:
        k += 1
        prod *= rng.random()
        if prod <= threshold:
            return k - 1


def _add_days_iso(start_iso: str, days: int) -> str:
    """Deterministic YYYY-MM-DD offset without datetime timezone overhead."""
    year, month, day = (int(part) for part in start_iso.split("-"))
    month_lengths = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    day += days
    while day > month_lengths[month - 1]:
        day -= month_lengths[month - 1]
        month += 1
        if month > 12:
            month = 1
            year += 1
    return f"{year:04d}-{month:02d}-{day:02d}"


def _classify_model_decision(predicted_pd: float) -> tuple[str, str]:
    if predicted_pd < DECISION_APPROVE_PD_MAX:
        return "LOW_RISK", "APPROVE"
    if predicted_pd < DECISION_REFER_PD_MAX:
        return "MODERATE_RISK", "REFER"
    return "HIGH_RISK", "DECLINE"


def generate_synthetic_cohorts(seed: int = DEFAULT_SEED) -> list[ScorecardRow]:
    """Generate deterministic baseline and current scoring cohorts with vintage outcomes."""
    rng = random.Random(seed)
    rows: list[ScorecardRow] = []

    for regime in COHORT_REGIMES:
        for segment in SEGMENTS:
            profile = SEGMENT_PROFILES[segment]
            vuln = profile.drift_vulnerability
            matured_cutoff = int(round(regime.n_per_segment * regime.matured_ratio))

            for idx in range(regime.n_per_segment):
                seq_num = len(rows) + 1
                account_id = f"MRM-{regime.cohort_id}-{seq_num:05d}"
                day_offset = int((idx / max(1, regime.n_per_segment)) * regime.end_date_days)
                scoring_date = _add_days_iso(regime.start_date, day_offset)

                # Latent borrower quality correlates features realistically.
                latent_quality = rng.gauss(0.0, 1.0)
                bureau_raw = (
                    profile.bureau_mean
                    + regime.bureau_shift * vuln
                    + 34.0 * latent_quality
                    + rng.gauss(0.0, math.sqrt(max(1.0, profile.bureau_std**2 - 34.0**2)))
                )
                bureau_score = int(round(_clamp(bureau_raw, 420.0, 900.0)))

                dti_foir = round(
                    _clamp(
                        profile.dti_mean
                        + regime.dti_shift * vuln
                        - 0.045 * latent_quality
                        + rng.gauss(0.0, profile.dti_std),
                        0.06,
                        0.92,
                    ),
                    4,
                )
                ltv_ratio = round(
                    _clamp(
                        profile.ltv_mean
                        + regime.ltv_shift * vuln
                        - 0.03 * latent_quality
                        + rng.gauss(0.0, profile.ltv_std),
                        0.10,
                        0.98,
                    ),
                    4,
                )
                utilization_pct = round(
                    _clamp(
                        profile.util_mean
                        + regime.util_shift * vuln
                        - 0.07 * latent_quality
                        + rng.gauss(0.0, profile.util_std),
                        0.02,
                        0.99,
                    ),
                    4,
                )
                delinq_lambda = max(0.05, profile.delinq_lambda * regime.delinq_rate_mult * (1.0 - 0.15 * latent_quality))
                delinq_12m_cnt = min(5, _sample_poisson(rng, delinq_lambda))

                exposure_amount = round(
                    math.exp(profile.exposure_logmean + rng.gauss(0.0, profile.exposure_logstd)),
                    2,
                )

                # Frozen scorecard log-odds evaluated identically across all cohorts.
                score_logit = round(
                    profile.logit_intercept
                    - 0.0175 * (bureau_score - 720.0)
                    + 3.10 * (dti_foir - 0.40)
                    + 1.35 * (ltv_ratio - 0.55)
                    + 2.15 * (utilization_pct - 0.45)
                    + 0.68 * delinq_12m_cnt,
                    6,
                )
                predicted_pd = round(_clamp(_sigmoid(score_logit), 0.0005, 0.9995), 6)
                scorecard_band, model_decision = _classify_model_decision(predicted_pd)

                # Simulate underwriter overrides and reason codes.
                override_flag = 0
                final_decision = model_decision
                override_direction = "NONE"
                override_reason_code = "NONE"

                if model_decision == "REFER" and rng.random() < regime.refer_override_prob:
                    override_flag = 1
                    final_decision = "APPROVE"
                    override_direction = "UPGRADE"
                    override_reason_code = rng.choice(
                        ("INCOME_VERIFIED_OFFLINE", "COLLATERAL_ENHANCEMENT", "RELATIONSHIP_TENURE")
                    )
                elif model_decision == "DECLINE" and rng.random() < regime.decline_upgrade_prob:
                    override_flag = 1
                    final_decision = "APPROVE"
                    override_direction = "UPGRADE"
                    override_reason_code = rng.choice(("POLICY_EXCEPTION_COMMITTEE", "RELATIONSHIP_TENURE"))
                elif model_decision == "APPROVE" and rng.random() < regime.conservative_downgrade_prob:
                    override_flag = 1
                    final_decision = "REFER"
                    override_direction = "DOWNGRADE"
                    override_reason_code = "CONSERVATIVE_TIGHTENING"

                # Simulate matured 12M default outcomes (last 20% of 2026Q3 remain unmatured).
                vintage_matured = 1 if idx < matured_cutoff else 0
                actual_default: int | None = None
                if vintage_matured == 1:
                    unmodeled_shock = rng.gauss(0.0, regime.unmodeled_noise_std) if regime.unmodeled_noise_std > 0 else 0.0
                    override_penalty = (
                        regime.override_adverse_logit
                        if (override_direction == "UPGRADE" and model_decision == "DECLINE")
                        else (0.15 * regime.override_adverse_logit if override_direction == "UPGRADE" else -0.25)
                        if override_flag == 1
                        else 0.0
                    )
                    true_logit = (
                        regime.latent_logit_scale * score_logit
                        + regime.latent_logit_shift * vuln
                        + unmodeled_shock
                        + override_penalty
                    )
                    true_prob = _clamp(_sigmoid(true_logit), 0.0002, 0.9998)
                    actual_default = 1 if rng.random() < true_prob else 0

                rows.append(
                    ScorecardRow(
                        account_id=account_id,
                        cohort_id=regime.cohort_id,
                        cohort_role=regime.cohort_role,
                        scoring_date=scoring_date,
                        segment=segment,
                        bureau_score=bureau_score,
                        dti_foir=dti_foir,
                        ltv_ratio=ltv_ratio,
                        utilization_pct=utilization_pct,
                        delinq_12m_cnt=delinq_12m_cnt,
                        exposure_amount=exposure_amount,
                        score_logit=score_logit,
                        predicted_pd=predicted_pd,
                        scorecard_band=scorecard_band,
                        model_decision=model_decision,
                        override_flag=override_flag,
                        final_decision=final_decision,
                        override_direction=override_direction,
                        override_reason_code=override_reason_code,
                        vintage_matured=vintage_matured,
                        actual_default=actual_default,
                    )
                )

    return rows


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _build_bin_edges(baseline_values: Sequence[float], num_bins: int = 10) -> list[float]:
    """Construct strictly increasing interior bin cutoffs from baseline values."""
    if not baseline_values:
        raise ValueError("Baseline distribution cannot be empty")
    sorted_vals = sorted(float(v) for v in baseline_values)
    max_val = sorted_vals[-1]
    raw_edges = [_quantile_sorted(sorted_vals, i / num_bins) for i in range(1, num_bins)]
    interior = sorted({edge for edge in raw_edges if edge < max_val})
    if not interior and sorted_vals[0] < max_val:
        interior = [0.5 * (sorted_vals[0] + max_val)]
    return interior


def _bin_counts(values: Sequence[float], interior_edges: Sequence[float]) -> list[int]:
    """Count observations into left-open/right-closed intervals defined by interior_edges."""
    counts = [0] * (len(interior_edges) + 1)
    for val in values:
        placed = False
        for idx, edge in enumerate(interior_edges):
            if val <= edge:
                counts[idx] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts


def compute_distribution_shift(
    baseline_values: Sequence[float],
    current_values: Sequence[float],
    bins: int = 10,
    epsilon: float = EPSILON,
) -> float:
    """Compute symmetric KL shift (PSI / CSI) anchored on baseline quantile bins.

    Zero-count bins are floored with ``epsilon`` and renormalized so shares sum
    strictly to 1.0, guaranteeing non-negativity (``shift >= 0.0``) by Gibbs' inequality.
    """
    if not baseline_values or not current_values:
        raise ValueError("Both baseline and current distributions must be non-empty")

    edges = _build_bin_edges(baseline_values, num_bins=bins)
    b_counts = _bin_counts(baseline_values, edges)
    c_counts = _bin_counts(current_values, edges)

    n_b = float(len(baseline_values))
    n_c = float(len(current_values))
    b_floored = [max(cnt / n_b, epsilon) for cnt in b_counts]
    c_floored = [max(cnt / n_c, epsilon) for cnt in c_counts]

    b_norm = sum(b_floored)
    c_norm = sum(c_floored)

    shift = 0.0
    for b_raw, c_raw in zip(b_floored, c_floored):
        p_i = b_raw / b_norm
        q_i = c_raw / c_norm
        shift += (q_i - p_i) * math.log(q_i / p_i)
    return max(0.0, shift)


def _pure_auc_roc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney U AUC-ROC in pure Python."""
    n = len(y_true)
    if n == 0:
        raise ValueError("Empty input for AUC-ROC")
    n_pos = sum(y_true)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC-ROC requires both positive and negative outcomes")

    indexed = sorted(enumerate(y_score), key=lambda item: item[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j

    pos_rank_sum = sum(ranks[idx] for idx, label in enumerate(y_true) if label == 1)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _pure_brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    if not y_true:
        raise ValueError("Empty input for Brier score")
    return sum((float(p) - float(y)) ** 2 for y, p in zip(y_true, y_prob)) / len(y_true)


def compute_ks_statistic(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute tie-aware Kolmogorov-Smirnov statistic in [0.0, 1.0]."""
    n = len(y_true)
    n_pos = sum(y_true)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("KS statistic requires both positive and negative outcomes")

    pairs = sorted(zip(y_score, y_true), key=lambda pair: pair[0], reverse=True)
    cum_pos = 0
    cum_neg = 0
    max_diff = 0.0
    i = 0
    while i < n:
        score_val = pairs[i][0]
        while i < n and pairs[i][0] == score_val:
            if pairs[i][1] == 1:
                cum_pos += 1
            else:
                cum_neg += 1
            i += 1
        diff = abs(cum_pos / n_pos - cum_neg / n_neg)
        if diff > max_diff:
            max_diff = diff
    return _clamp(max_diff, 0.0, 1.0)


def _chi2_survival_prob(chi2_stat: float, df: int) -> float:
    """Upper-tail chi-square survival probability P(X >= chi2_stat) via pure Python math."""
    if df <= 0:
        raise ValueError("Degrees of freedom must be positive")
    if chi2_stat <= 0.0:
        return 1.0

    a = 0.5 * df
    x = 0.5 * chi2_stat
    log_prefactor = -x + a * math.log(x) - math.lgamma(a)

    if x < a + 1.0:
        # Power series for lower regularized incomplete gamma P(a, x).
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-13:
                break
        lower_p = math.exp(log_prefactor) * total
        return _clamp(1.0 - lower_p, 0.0, 1.0)

    # Modified Lentz continued fraction for upper regularized incomplete gamma Q(a, x).
    fp_min = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fp_min
    d = 1.0 / b if abs(b) > fp_min else 1.0 / fp_min
    h = d
    for idx in range(1, 1000):
        an = -idx * (idx - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fp_min:
            d = fp_min
        c = b + an / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return _clamp(math.exp(log_prefactor) * h, 0.0, 1.0)


def compute_hosmer_lemeshow(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    scope_type: str,
    scope_name: str,
    num_groups: int = 10,
) -> tuple[float, int, float, list[CalibrationBucket]]:
    """Compute Hosmer-Lemeshow-style decile calibration table, H-statistic, df, and p-value."""
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute Hosmer-Lemeshow calibration on empty matured sample")

    groups = min(num_groups, n)
    sorted_pairs = sorted(zip(y_prob, y_true), key=lambda item: item[0])

    buckets: list[CalibrationBucket] = []
    h_stat = 0.0
    for g in range(groups):
        lo = (g * n) // groups
        hi = ((g + 1) * n) // groups
        chunk = sorted_pairs[lo:hi]
        cnt = len(chunk)
        obs = sum(label for _, label in chunk)
        mean_pd = sum(prob for prob, _ in chunk) / cnt
        expected = cnt * mean_pd
        denom = max(cnt * mean_pd * (1.0 - mean_pd), 1e-9)
        contrib = ((obs - expected) ** 2) / denom
        h_stat += contrib
        buckets.append(
            CalibrationBucket(
                scope_type=scope_type,
                scope_name=scope_name,
                decile=g + 1,
                account_count=cnt,
                observed_defaults=obs,
                expected_defaults=round(expected, 4),
                avg_predicted_pd=round(mean_pd, 6),
                observed_default_rate=round(obs / cnt, 6),
                min_pd=round(chunk[0][0], 6),
                max_pd=round(chunk[-1][0], 6),
                hl_chi2_contrib=round(contrib, 6),
            )
        )

    df = max(1, groups - 2)
    pvalue = _chi2_survival_prob(h_stat, df)
    return max(0.0, h_stat), df, pvalue, buckets


def _compute_discrimination_and_brier(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    use_pure_python: bool,
) -> tuple[float, float, float, float]:
    """Compute (auc_roc, gini, ks_stat, brier_score) via sklearn/numpy or pure Python."""
    if not use_pure_python and HAS_SCI_STACK:
        y_arr = np.asarray(y_true, dtype=np.int64)
        p_arr = np.asarray(y_prob, dtype=np.float64)
        auc = float(roc_auc_score(y_arr, p_arr))
        brier = float(brier_score_loss(y_arr, p_arr))
    else:
        auc = _pure_auc_roc(y_true, y_prob)
        brier = _pure_brier_score(y_true, y_prob)

    gini = 2.0 * auc - 1.0
    ks_stat = compute_ks_statistic(y_true, y_prob)
    return auc, gini, ks_stat, brier


def _evaluate_upper_breach(value: float, amber: float, red: float, label: str, fmt: str = ".4f") -> tuple[RagStatus, str | None]:
    if value >= red:
        return "RED", f"{label}={value:{fmt}} (>= {red:{fmt}})"
    if value >= amber:
        return "AMBER", f"{label}={value:{fmt}} (>= {amber:{fmt}})"
    return "GREEN", None


def _evaluate_lower_breach(value: float, amber_min: float, red_min: float, label: str, fmt: str = ".4f") -> tuple[RagStatus, str | None]:
    if value < red_min:
        return "RED", f"{label}={value:{fmt}} (< {red_min:{fmt}})"
    if value < amber_min:
        return "AMBER", f"{label}={value:{fmt}} (< {amber_min:{fmt}})"
    return "GREEN", None


def evaluate_governance_tier(
    *,
    cohort_role: str,
    psi: float,
    max_csi: float,
    auc_roc: float,
    gini_drop: float,
    ks_stat: float,
    hl_pvalue: float,
    pd_odr_abs_gap_bps: float,
    override_rate: float,
    high_risk_upgrade_rate: float,
    thresholds: GovernanceThresholds,
) -> tuple[RagStatus, list[str], str]:
    """Evaluate deterministic GREEN / AMBER / RED tier and governance action."""
    if cohort_role == "BASELINE":
        return "GREEN", [], "Baseline reference cohort; benchmark locked for ongoing surveillance."

    checks: list[tuple[RagStatus, str | None]] = [
        _evaluate_upper_breach(psi, thresholds.psi_amber, thresholds.psi_red, "PSI"),
        _evaluate_upper_breach(max_csi, thresholds.csi_amber, thresholds.csi_red, "Max_CSI"),
        _evaluate_lower_breach(auc_roc, thresholds.auc_amber_min, thresholds.auc_red_min, "AUC"),
        _evaluate_upper_breach(gini_drop, thresholds.gini_drop_amber, thresholds.gini_drop_red, "Gini_Drop"),
        _evaluate_lower_breach(ks_stat, thresholds.ks_amber_min, thresholds.ks_red_min, "KS"),
        _evaluate_lower_breach(hl_pvalue, thresholds.hl_pvalue_amber, thresholds.hl_pvalue_red, "HL_p"),
        _evaluate_upper_breach(
            pd_odr_abs_gap_bps,
            thresholds.pd_odr_gap_amber_bps,
            thresholds.pd_odr_gap_red_bps,
            "PD_ODR_Gap_bps",
            ".1f",
        ),
        _evaluate_upper_breach(
            override_rate,
            thresholds.override_rate_amber,
            thresholds.override_rate_red,
            "Override_Rate",
            ".2%",
        ),
        _evaluate_upper_breach(
            high_risk_upgrade_rate,
            thresholds.high_risk_upgrade_rate_amber,
            thresholds.high_risk_upgrade_rate_red,
            "HighRisk_Upgrade_Rate",
            ".2%",
        ),
    ]

    overall: RagStatus = "GREEN"
    breaches: list[str] = []
    for status, msg in checks:
        if RAG_RANK[status] > RAG_RANK[overall]:
            overall = status
        if msg is not None:
            breaches.append(f"[{status}] {msg}")

    if overall == "RED":
        action = "Escalate to MRC within 5 business days; initiate recalibration/redevelopment and cap high-risk overrides."
    elif overall == "AMBER":
        action = "Trigger 2LoD targeted deep-dive, tighten override approvals, and run monthly watch monitoring."
    else:
        action = "BAU quarterly monitoring; model operating within approved validation boundaries."

    return overall, breaches, action


def _evaluate_slice(
    *,
    scope_type: str,
    cohort_id: str,
    segment: str,
    cohort_role: str,
    slice_rows: Sequence[ScorecardRow],
    baseline_rows: Sequence[ScorecardRow],
    baseline_gini: float | None,
    thresholds: GovernanceThresholds,
    use_pure_python: bool,
) -> tuple[GovernanceSummaryRow, list[FeatureDriftRow], list[CalibrationBucket]]:
    """Compute full drift, discrimination, calibration, and override metrics for one slice."""
    scope_name = cohort_id if scope_type == "COHORT" else f"{cohort_id}|{segment}"
    baseline_pds = [r.predicted_pd for r in baseline_rows]
    current_pds = [r.predicted_pd for r in slice_rows]
    psi = 0.0 if cohort_role == "BASELINE" and scope_type == "COHORT" else compute_distribution_shift(baseline_pds, current_pds)

    feature_drift: list[FeatureDriftRow] = []
    max_csi = 0.0
    max_csi_feature = FEATURE_NAMES[0]
    for feat in FEATURE_NAMES:
        b_vals = [float(getattr(r, feat)) for r in baseline_rows]
        c_vals = [float(getattr(r, feat)) for r in slice_rows]
        csi_val = 0.0 if (cohort_role == "BASELINE" and scope_type == "COHORT") else compute_distribution_shift(b_vals, c_vals)
        b_mean = sum(b_vals) / len(b_vals)
        c_mean = sum(c_vals) / len(c_vals)
        csi_status, _ = _evaluate_upper_breach(csi_val, thresholds.csi_amber, thresholds.csi_red, feat)
        feature_drift.append(
            FeatureDriftRow(
                cohort_id=cohort_id,
                segment=segment,
                feature_name=feat,
                baseline_mean=round(b_mean, 4),
                current_mean=round(c_mean, 4),
                mean_shift=round(c_mean - b_mean, 4),
                csi=round(csi_val, 6),
                csi_status=csi_status,
            )
        )
        if csi_val >= max_csi:
            max_csi = csi_val
            max_csi_feature = feat

    matured = [r for r in slice_rows if r.vintage_matured == 1 and r.actual_default is not None]
    y_true = [int(r.actual_default) for r in matured if r.actual_default is not None]
    y_prob = [r.predicted_pd for r in matured]

    auc_roc, gini, ks_stat, brier = _compute_discrimination_and_brier(y_true, y_prob, use_pure_python=use_pure_python)
    ref_gini = gini if baseline_gini is None else baseline_gini
    gini_drop = max(0.0, ref_gini - gini) if cohort_role != "BASELINE" else 0.0

    avg_pred_pd = sum(y_prob) / len(y_prob)
    odr = sum(y_true) / len(y_true)
    pd_odr_gap_bps = (odr - avg_pred_pd) * 10000.0

    hl_stat, hl_df, hl_pvalue, hl_buckets = compute_hosmer_lemeshow(
        y_true=y_true,
        y_prob=y_prob,
        scope_type=scope_type,
        scope_name=scope_name,
    )

    scored_count = len(slice_rows)
    total_exposure = sum(r.exposure_amount for r in slice_rows)
    override_rows = [r for r in slice_rows if r.override_flag == 1]
    high_risk_upgrades = [r for r in slice_rows if r.model_decision == "DECLINE" and r.final_decision == "APPROVE"]
    override_rate = len(override_rows) / scored_count
    high_risk_upgrade_rate = len(high_risk_upgrades) / scored_count

    matured_ovr = [r for r in matured if r.override_flag == 1 and r.actual_default is not None]
    matured_non_ovr = [r for r in matured if r.override_flag == 0 and r.actual_default is not None]
    overridden_odr = (
        round(sum(int(r.actual_default) for r in matured_ovr if r.actual_default is not None) / len(matured_ovr), 6)
        if matured_ovr
        else None
    )
    non_overridden_odr = (
        round(sum(int(r.actual_default) for r in matured_non_ovr if r.actual_default is not None) / len(matured_non_ovr), 6)
        if matured_non_ovr
        else None
    )

    overall_status, breaches, action = evaluate_governance_tier(
        cohort_role=cohort_role,
        psi=psi,
        max_csi=max_csi,
        auc_roc=auc_roc,
        gini_drop=gini_drop,
        ks_stat=ks_stat,
        hl_pvalue=hl_pvalue,
        pd_odr_abs_gap_bps=abs(pd_odr_gap_bps),
        override_rate=override_rate,
        high_risk_upgrade_rate=high_risk_upgrade_rate,
        thresholds=thresholds,
    )

    summary = GovernanceSummaryRow(
        scope_type=scope_type,
        cohort_id=cohort_id,
        segment=segment,
        cohort_role=cohort_role,
        scored_count=scored_count,
        matured_count=len(matured),
        total_exposure=round(total_exposure, 2),
        psi=round(psi, 6),
        max_csi=round(max_csi, 6),
        max_csi_feature=max_csi_feature,
        auc_roc=round(auc_roc, 6),
        gini=round(gini, 6),
        gini_drop_vs_baseline=round(gini_drop, 6),
        ks_stat=round(ks_stat, 6),
        brier_score=round(brier, 6),
        avg_predicted_pd=round(avg_pred_pd, 6),
        observed_default_rate=round(odr, 6),
        pd_odr_gap_bps=round(pd_odr_gap_bps, 2),
        hl_statistic=round(hl_stat, 4),
        hl_df=hl_df,
        hl_pvalue=round(hl_pvalue, 6),
        override_count=len(override_rows),
        override_rate=round(override_rate, 6),
        high_risk_upgrade_count=len(high_risk_upgrades),
        high_risk_upgrade_rate=round(high_risk_upgrade_rate, 6),
        overridden_odr=overridden_odr,
        non_overridden_odr=non_overridden_odr,
        overall_status=overall_status,
        breached_controls="; ".join(breaches) if breaches else "NONE",
        governance_action=action,
    )
    return summary, feature_drift, hl_buckets


def _build_override_summary(records: Sequence[ScorecardRow]) -> list[dict[str, Any]]:
    """Aggregate override counts, rates, and matured outcome rates by cohort and reason."""
    cohort_totals: dict[str, int] = {}
    grouped: dict[tuple[str, int, str, str], list[ScorecardRow]] = {}
    for row in records:
        cohort_totals[row.cohort_id] = cohort_totals.get(row.cohort_id, 0) + 1
        key = (row.cohort_id, row.override_flag, row.override_direction, row.override_reason_code)
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for cohort_id in COHORT_ORDER:
        matching_keys = sorted(k for k in grouped if k[0] == cohort_id)
        for key in matching_keys:
            bucket = grouped[key]
            matured = [r for r in bucket if r.vintage_matured == 1 and r.actual_default is not None]
            matured_defaults = sum(int(r.actual_default) for r in matured if r.actual_default is not None)
            summary_rows.append(
                {
                    "cohort_id": key[0],
                    "override_flag": key[1],
                    "override_direction": key[2],
                    "override_reason_code": key[3],
                    "account_count": len(bucket),
                    "cohort_share": round(len(bucket) / cohort_totals[cohort_id], 6),
                    "total_exposure": round(sum(r.exposure_amount for r in bucket), 2),
                    "avg_predicted_pd": round(sum(r.predicted_pd for r in bucket) / len(bucket), 6),
                    "matured_count": len(matured),
                    "matured_defaults": matured_defaults,
                    "observed_default_rate": round(matured_defaults / len(matured), 6) if matured else None,
                }
            )
    return summary_rows


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]], use_pure_python: bool) -> None:
    if not use_pure_python and HAS_SCI_STACK:
        frame = pd.DataFrame(rows, columns=fieldnames)
        if "actual_default" in frame.columns:
            frame["actual_default"] = frame["actual_default"].astype("Int64")
        frame.to_csv(path, index=False, lineterminator="\n")
        return

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            formatted = {k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames}
            writer.writerow(formatted)


def export_audit_pack(result: GovernanceAuditResult, output_dir: Path, use_pure_python: bool) -> dict[str, str]:
    """Write deterministic CSV tables and JSON audit pack to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    scored_fields = list(ScorecardRow.__dataclass_fields__.keys())
    scorecard_fields = list(GovernanceSummaryRow.__dataclass_fields__.keys())
    csi_fields = list(FeatureDriftRow.__dataclass_fields__.keys())
    cal_fields = list(CalibrationBucket.__dataclass_fields__.keys())
    ovr_fields = [
        "cohort_id",
        "override_flag",
        "override_direction",
        "override_reason_code",
        "account_count",
        "cohort_share",
        "total_exposure",
        "avg_predicted_pd",
        "matured_count",
        "matured_defaults",
        "observed_default_rate",
    ]

    paths = {
        "scored_cohorts": output_dir / "scored_cohorts.csv",
        "monitoring_scorecard": output_dir / "monitoring_scorecard.csv",
        "feature_drift_csi": output_dir / "feature_drift_csi.csv",
        "calibration_buckets": output_dir / "calibration_buckets.csv",
        "override_exception_summary": output_dir / "override_exception_summary.csv",
        "governance_audit_pack": output_dir / "governance_audit_pack.json",
    }

    _write_csv(paths["scored_cohorts"], scored_fields, [asdict(r) for r in result.records], use_pure_python)
    _write_csv(paths["monitoring_scorecard"], scorecard_fields, [asdict(r) for r in result.scorecard_rows], use_pure_python)
    _write_csv(paths["feature_drift_csi"], csi_fields, [asdict(r) for r in result.feature_drift_rows], use_pure_python)
    _write_csv(paths["calibration_buckets"], cal_fields, [asdict(r) for r in result.calibration_buckets], use_pure_python)
    _write_csv(paths["override_exception_summary"], ovr_fields, result.override_summary_rows, use_pure_python)

    paths["governance_audit_pack"].write_text(
        json.dumps(result.audit_pack, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {name: str(file_path) for name, file_path in paths.items()}


def run_governance_pipeline(
    seed: int = DEFAULT_SEED,
    output_dir: Path | None = Path("data"),
    thresholds: GovernanceThresholds | None = None,
    pure_python: bool = False,
) -> GovernanceAuditResult:
    """Execute the full MRM monitoring & governance evaluation pipeline."""
    use_pure_python = pure_python or not HAS_SCI_STACK
    active_thresholds = thresholds or GovernanceThresholds()
    records = generate_synthetic_cohorts(seed=seed)

    by_cohort: dict[str, list[ScorecardRow]] = {cid: [] for cid in COHORT_ORDER}
    by_cohort_seg: dict[tuple[str, str], list[ScorecardRow]] = {}
    for row in records:
        by_cohort[row.cohort_id].append(row)
        by_cohort_seg.setdefault((row.cohort_id, row.segment), []).append(row)

    baseline_all = by_cohort[BASELINE_COHORT_ID]
    scorecard_rows: list[GovernanceSummaryRow] = []
    feature_drift_rows: list[FeatureDriftRow] = []
    calibration_buckets: list[CalibrationBucket] = []

    # 1. Cohort-level scorecard evaluation (anchored on 2025H1 baseline).
    baseline_cohort_summary, base_csi, base_cal = _evaluate_slice(
        scope_type="COHORT",
        cohort_id=BASELINE_COHORT_ID,
        segment="ALL",
        cohort_role="BASELINE",
        slice_rows=baseline_all,
        baseline_rows=baseline_all,
        baseline_gini=None,
        thresholds=active_thresholds,
        use_pure_python=use_pure_python,
    )
    scorecard_rows.append(baseline_cohort_summary)
    feature_drift_rows.extend(base_csi)
    calibration_buckets.extend(base_cal)

    baseline_gini_all = baseline_cohort_summary.gini
    for cohort_id in COHORT_ORDER:
        if cohort_id == BASELINE_COHORT_ID:
            continue
        summary, csi_rows, cal_rows = _evaluate_slice(
            scope_type="COHORT",
            cohort_id=cohort_id,
            segment="ALL",
            cohort_role="CURRENT",
            slice_rows=by_cohort[cohort_id],
            baseline_rows=baseline_all,
            baseline_gini=baseline_gini_all,
            thresholds=active_thresholds,
            use_pure_python=use_pure_python,
        )
        scorecard_rows.append(summary)
        feature_drift_rows.extend(csi_rows)
        calibration_buckets.extend(cal_rows)

    # 2. Segment-level scorecard evaluation (each segment anchored on its own baseline cohort).
    baseline_seg_gini: dict[str, float] = {}
    for segment in SEGMENTS:
        base_seg_rows = by_cohort_seg[(BASELINE_COHORT_ID, segment)]
        seg_summary, _, _ = _evaluate_slice(
            scope_type="SEGMENT",
            cohort_id=BASELINE_COHORT_ID,
            segment=segment,
            cohort_role="BASELINE",
            slice_rows=base_seg_rows,
            baseline_rows=base_seg_rows,
            baseline_gini=None,
            thresholds=active_thresholds,
            use_pure_python=use_pure_python,
        )
        baseline_seg_gini[segment] = seg_summary.gini
        scorecard_rows.append(seg_summary)

        for cohort_id in COHORT_ORDER:
            if cohort_id == BASELINE_COHORT_ID:
                continue
            seg_rows = by_cohort_seg[(cohort_id, segment)]
            summary, csi_rows, _ = _evaluate_slice(
                scope_type="SEGMENT",
                cohort_id=cohort_id,
                segment=segment,
                cohort_role="CURRENT",
                slice_rows=seg_rows,
                baseline_rows=base_seg_rows,
                baseline_gini=baseline_seg_gini[segment],
                thresholds=active_thresholds,
                use_pure_python=use_pure_python,
            )
            scorecard_rows.append(summary)
            feature_drift_rows.extend(csi_rows)

    override_summary_rows = _build_override_summary(records)
    cohort_summaries = [asdict(r) for r in scorecard_rows if r.scope_type == "COHORT"]
    worst_current = max(
        (r for r in scorecard_rows if r.scope_type == "COHORT" and r.cohort_role == "CURRENT"),
        key=lambda r: RAG_RANK[r.overall_status],
    )

    backend_name = "pure-python" if use_pure_python else "numpy-pandas-sklearn"
    audit_pack: dict[str, Any] = {
        "metadata": {
            "engine": "Model Monitoring & Risk Governance Engine",
            "author": "Devendra Singh Rajawat (devendrasinghr284)",
            "consulting_practice": "Pinkraj Dev Consultancy Services Pvt. Ltd.",
            "regulatory_framing": "SR 26-2 (April 2026 superseding SR 11-7) & Basel MRM Auditability",
            "as_of_date": AS_OF_DATE,
            "seed": seed,
            "backend": backend_name,
            "total_scored_records": len(records),
            "matured_records": sum(1 for r in records if r.vintage_matured == 1),
            "overall_portfolio_status": worst_current.overall_status,
        },
        "thresholds": asdict(active_thresholds),
        "cohort_scorecard": cohort_summaries,
        "segment_scorecard": [asdict(r) for r in scorecard_rows if r.scope_type == "SEGMENT"],
        "override_summary": override_summary_rows,
    }

    result = GovernanceAuditResult(
        as_of_date=AS_OF_DATE,
        seed=seed,
        backend=backend_name,
        thresholds=active_thresholds,
        records=records,
        scorecard_rows=scorecard_rows,
        feature_drift_rows=feature_drift_rows,
        calibration_buckets=calibration_buckets,
        override_summary_rows=override_summary_rows,
        audit_pack=audit_pack,
    )

    if output_dir is not None:
        result.exported_files = export_audit_pack(result, output_dir, use_pure_python=use_pure_python)

    return result


def render_ascii_dashboard(result: GovernanceAuditResult) -> str:
    """Render a pure-ASCII governance summary safe across cp1252 and UTF-8 consoles."""
    cohort_rows = [r for r in result.scorecard_rows if r.scope_type == "COHORT"]
    lines = [
        "=" * 106,
        f"MODEL MONITORING & RISK GOVERNANCE SCORECARD | As-Of: {result.as_of_date} | Seed: {result.seed} | Backend: {result.backend}",
        "=" * 106,
        f"{'Cohort':<8} {'Role':<9} {'Scored':>6} {'Mat':>5} {'PSI':>7} {'MaxCSI':>7} {'AUC':>6} {'Gini':>6} {'KS':>6} {'Brier':>7} {'HL_p':>7} {'Ovr%':>6} {'Tier':<6}",
        "-" * 106,
    ]
    for r in cohort_rows:
        lines.append(
            f"{r.cohort_id:<8} {r.cohort_role:<9} {r.scored_count:>6d} {r.matured_count:>5d} "
            f"{r.psi:>7.4f} {r.max_csi:>7.4f} {r.auc_roc:>6.4f} {r.gini:>6.4f} {r.ks_stat:>6.4f} "
            f"{r.brier_score:>7.4f} {r.hl_pvalue:>7.4f} {r.override_rate * 100:>5.2f}% {r.overall_status:<6}"
        )

    lines.append("-" * 106)
    lines.append("BREACH SUMMARY & GOVERNANCE ACTIONS:")
    for r in cohort_rows:
        if r.breached_controls != "NONE":
            lines.append(f"  [{r.cohort_id} -> {r.overall_status}] {r.breached_controls}")
            lines.append(f"     Action: {r.governance_action}")

    seg_latest = [r for r in result.scorecard_rows if r.scope_type == "SEGMENT" and r.cohort_id == "2026Q3"]
    if seg_latest:
        lines.append("-" * 106)
        lines.append("LATEST COHORT (2026Q3) SEGMENT BREAKDOWN:")
        for r in seg_latest:
            lines.append(
                f"  {r.segment:<18} | PSI={r.psi:.4f} | MaxCSI={r.max_csi:.4f} ({r.max_csi_feature}) | "
                f"Gini={r.gini:.4f} | ODR={r.observed_default_rate * 100:.2f}% vs PD={r.avg_predicted_pd * 100:.2f}% | "
                f"Ovr={r.override_rate * 100:.2f}% | Tier={r.overall_status}"
            )
    lines.append("=" * 106)
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Model Monitoring & Risk Governance Engine")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic PRNG seed (default: 42)")
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Directory for CSV/JSON audit exports")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON file overriding GovernanceThresholds")
    parser.add_argument(
        "--pure-python",
        action="store_true",
        help="Force pure-Python execution path even when numpy/pandas/sklearn are installed",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    thresholds = GovernanceThresholds.from_json(args.config) if args.config else GovernanceThresholds()
    result = run_governance_pipeline(
        seed=args.seed,
        output_dir=args.output_dir,
        thresholds=thresholds,
        pure_python=args.pure_python,
    )
    print(render_ascii_dashboard(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
