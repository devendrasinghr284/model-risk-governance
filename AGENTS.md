# AGENTS.md — Repository Invariants & Governance Guardrails

This file defines non-negotiable engineering and model-risk invariants for **`model-risk-governance` (Model Monitoring & Risk Governance Engine)**.

## 1. Data Privacy & Synthetic-Only Mandate
- **Synthetic Data Only:** All borrower records, credit scores, risk features, default flags, and override logs in `src/` and `data/` MUST be 100% synthetically generated. Never commit real customer PII, account identifiers, national IDs, or proprietary bank extracts.
- **Zero Network Calls & Zero Secrets:** All scripts, SQL tests, and pytest suites MUST execute completely offline with zero external HTTP calls and zero hardcoded API keys, tokens, or credentials.

## 2. Determinism & Reproducibility
- **Explicit Seeds:** All stochastic simulation MUST use an isolated `random.Random(seed)` instance (default `seed = 42`, configurable via `--seed`), never unseeded global random state.
- **Stable Ordering & Fixed As-Of Date:** Exported CSV and JSON files in `data/` MUST use deterministic row sorting, fixed `as_of_date` (`2026-12-31`), and deterministic JSON key ordering so repeated runs with identical parameters produce byte-identical artifacts.

## 3. Mathematical & Metric Invariants
- **Population & Feature Drift (`PSI`, `CSI`):**
  - Computed across baseline-anchored bins with epsilon smoothing (`1e-6`) and post-floor renormalization so bin distributions sum to `1.0`.
  - Both `PSI` and `CSI` MUST satisfy `>= 0.0` (never negative or `NaN`).
- **Discrimination (`AUC-ROC`, `Gini`, `KS`):**
  - `0.0 <= AUC <= 1.0`, `Gini = 2.0 * AUC - 1.0` (`-1.0 <= Gini <= 1.0`), and `0.0 <= KS <= 1.0`.
  - Outcomes-based discrimination and calibration metrics MUST filter strictly to matured vintages (`vintage_matured == 1` / non-null `actual_default`).
- **Calibration (`Brier`, `Hosmer-Lemeshow`):**
  - `0.0 <= Brier <= 1.0`.
  - Hosmer-Lemeshow decile bucket counts MUST sum to total matured cohort observations $N$; predicted PD and observed default rates MUST lie in `[0.0, 1.0]`; $\hat{H} \ge 0.0$ and $0.0 \le p \le 1.0$.
- **Override & Exception Controls:**
  - `0.0 <= high_risk_upgrade_rate <= total_override_rate <= 1.0`.
  - Population drift (`PSI`/`CSI`) and override rates MUST evaluate across all scored applications (matured and unmatured), while override outcome rates evaluate on matured vintages.

## 4. Governance Tiering & Backend Parity
- **RAG Tier Domain:** Governance tier outputs MUST belong strictly to `{"GREEN", "AMBER", "RED"}` and roll up deterministically via worst-of breach evaluation against `GovernanceThresholds`.
- **Dual-Backend Consistency:** Running `src/governance_engine.py` with `numpy`/`pandas`/`scikit-learn` vs. `--pure-python` fallback MUST agree within `1e-9` across all numeric metrics and produce identical RAG tiers.
- **SQL-to-Python Parity:** `sql/model_monitoring_mart.sql` MUST execute cleanly on standard SQLite/ANSI engines and match Python cohort counts, observed default rates, average predicted PDs, and override rates within `1e-9`.

## 5. Cross-Platform Safety & Required Verification
- Terminal stdout tables MUST use pure ASCII so Windows (`cp1252`) and Linux CI (`UTF-8`) render without encoding errors.
- Before committing or pushing any change, run and verify:
  ```bash
  python src/governance_engine.py
  pytest -q
  ```
