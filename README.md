# Model Monitoring & Risk Governance Engine (`model-risk-governance`)

An end-to-end, deterministic **Model Risk Management (MRM)** monitoring, validation, and governance engine built for **Model Validation**, **Model Risk Governance**, and **Basel / Supervisory Review** workflows—combining population & feature drift diagnostics (`PSI`, `CSI`), discrimination (`AUC-ROC`, `Gini`, `KS`), calibration (`Brier score`, `Hosmer-Lemeshow` decile buckets), and underwriting override back-testing with configurable `GREEN` / `AMBER` / `RED` escalation controls.

**Author:** Devendra Singh Rajawat ([GitHub: `devendrasinghr284`](https://github.com/devendrasinghr284))  
**Practice:** Pinkraj Dev Consultancy Services Pvt. Ltd.  
**Supervisory Alignment:** SR 26-2 (April 2026, superseding SR 11-7) · Basel IRB / BCBS `d350` Auditability  
**License:** [MIT](LICENSE)

---

## Architecture

```mermaid
flowchart LR
    A["Synthetic Credit Scorecard Generator<br/>(2025H1 Baseline + 2026Q1-Q3 Current, Seed=42)"] --> B["ANSI SQL Monitoring Mart<br/>(sql/model_monitoring_mart.sql)"]
    A --> C["Drift & Stability Engine<br/>(PSI & 5-Feature CSI)"]
    A --> D["Matured Vintage Outcomes Engine<br/>(AUC / Gini / KS / Brier / Hosmer-Lemeshow)"]
    A --> E["Override & Exception Analyzer<br/>(Upgrade Rate & Overridden ODR)"]
    C --> F["Configurable RAG Tier Router<br/>(GREEN / AMBER / RED Thresholds)"]
    D --> F
    E --> F
    F --> G["Audit-Pack Exports (data/)<br/>CSV Scorecards & JSON Evidence"]
    F --> H["2LoD Validation & MRC Escalation<br/>(docs/case-brief.md & Memo Template)"]
```

### Regulatory Framing & Three MRM Validation Pillars
- **Supervisory Context:** In **April 2026**, **SR 26-2** superseded **SR 11-7**, shifting formal U.S. supervisory guidance toward a **risk-based, proportional, materiality-driven** perimeter (oriented toward institutions above \$30B in assets, excluding basic deterministic spreadsheet calculators and placing generative/agentic AI under separate internal AI governance). For credit underwriting and capital scorecards, however, **internal validation rigor, override tracking, and Basel-style auditability** remain mandatory.
- **Pillar 1 — Conceptual Soundness & Model Design:** Explicit frozen logistic scorecard specification (`bureau_score`, `dti_foir`, `ltv_ratio`, `utilization_pct`, `delinq_12m_cnt`), multi-segment architecture (`Retail_Unsecured`, `Retail_Secured`, `SME_WorkingCap`), assumptions/limitations register, and challenger benchmarking ([Case Brief](docs/case-brief.md), [Validation Memo Template](docs/mrm-validation-memo-template.md)).
- **Pillar 2 — Ongoing Monitoring & Outcomes Analysis:** Automated baseline-anchored `PSI` & `CSI`, matured-vintage (`vintage_matured = 1`) `AUC-ROC` / `Gini` / `KS`, `Brier score`, `PD vs ODR` bps gap, `Hosmer-Lemeshow` decile tables, and override back-testing ([Engine](src/governance_engine.py), [SQL Mart](sql/model_monitoring_mart.sql)).
- **Pillar 3 — Governance, Independence & Vendor Controls:** Three Lines of Defense (3LoD) charter, materiality tiers (`Tier 1–3`), override escalation workflow, remediation SLAs (`30/60/90/180` days), and third-party vendor review checklist ([Case Brief](docs/case-brief.md)).

---

## Repository Structure

```text
model-risk-governance/
├── .github/workflows/ci.yml             # Python 3.11 CI: pure-Python check, full run & pytest -q
├── AGENTS.md                            # Repo invariants (synthetic-only, determinism, SQL parity)
├── LICENSE                              # MIT License
├── README.md                            # Architecture, quick start, scorecard & repo links
├── pyproject.toml                       # Package metadata and pytest configuration
├── requirements.txt                     # Minimal dependencies (numpy, pandas, scikit-learn, pytest)
├── docs/
│   ├── case-brief.md                    # SR 26-2 / Basel MRM charter, materiality, overrides & vendor checklist
│   └── mrm-validation-memo-template.md  # Audit-ready validation memo & findings SLA template
├── sql/
│   └── model_monitoring_mart.sql        # Portable ANSI SQL CTE mart (cohort, CSI, HL deciles, overrides)
├── src/
│   ├── __init__.py
│   └── governance_engine.py             # Core synthetic generator, MRM metrics, RAG tiering & CLI
├── data/                                # Deterministic CSV & JSON audit-pack exports (seed=42)
│   ├── scored_cohorts.csv
│   ├── monitoring_scorecard.csv
│   ├── feature_drift_csi.csv
│   ├── calibration_buckets.csv
│   ├── override_exception_summary.csv
│   └── governance_audit_pack.json
└── tests/
    └── test_governance_engine.py        # pytest unit, RAG, dual-backend & SQLite SQL parity suite
```

---

## Quick Start

### 1. Standard Run (`numpy`, `pandas`, `scikit-learn`, `pytest`)
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python src/governance_engine.py
pytest -q
```

### 2. Zero-Dependency Pure-Python Fallback
`src/governance_engine.py` includes a numerically equivalent pure-Python standard library implementation (including tie-aware Mann-Whitney `AUC-ROC`, `KS`, `Brier`, and a self-contained pure-Python chi-square survival function for `Hosmer-Lemeshow` $p$-values with zero `scipy` dependency):
```bash
python src/governance_engine.py --pure-python
```

### 3. CLI Options
```bash
python src/governance_engine.py --seed 42 --output-dir data --config path/to/thresholds.json
```
- `--seed`: Deterministic PRNG seed (default: `42`)
- `--output-dir`: Target directory for CSV/JSON audit-pack exports (default: `data`)
- `--config`: Optional JSON file overriding `GovernanceThresholds`
- `--pure-python`: Force standard-library execution path

---

## Sample Governance Scorecard (`Seed: 42`, `As-Of: 2026-12-31`)

Generated deterministically across **7,500 scored accounts** (`3,000` baseline + `4,500` current; `7,200` matured vintage outcomes):

### 1. Cohort-Level Governance Summary

| Cohort | Role | Scored | Matured | PSI | Max CSI (Driver) | AUC-ROC | Gini | KS | Brier | HL p-val | Override % | Tier |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `2025H1` | `BASELINE` | 3,000 | 3,000 | 0.0000 | 0.0000 (`baseline`) | 0.8140 | 0.6279 | 0.5019 | 0.0550 | 0.0822 | 3.33% | `GREEN` |
| `2026Q1` | `CURRENT` | 1,500 | 1,500 | 0.0072 | 0.0118 (`ltv_ratio`) | 0.8153 | 0.6307 | 0.4892 | 0.0565 | 0.3546 | 4.07% | `GREEN` |
| `2026Q2` | `CURRENT` | 1,500 | 1,500 | 0.1217 | 0.0887 (`dti_foir`) | 0.8012 | 0.6024 | 0.4765 | 0.0894 | 0.0128 | 7.00% | `AMBER` |
| `2026Q3` | `CURRENT` | 1,500 | 1,200 | 0.6086 | 0.3611 (`dti_foir`) | 0.7083 | 0.4167 | 0.3234 | 0.2508 | 0.0000 | 11.40% | `RED` |

### 2. Override & Calibration Outcomes Snapshot

| Cohort | Avg Pred PD | Observed Default Rate | PD-ODR Gap | Total Override % | High-Risk Upgrade % (`DECLINE -> APPROVE`) | Overridden ODR | Non-Overridden ODR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2025H1` | 6.97% | 6.70% | -27.5 bps | 3.33% | 0.20% | 7.00% | 6.69% |
| `2026Q1` | 7.12% | 7.33% | +21.5 bps | 4.07% | 0.40% | 6.56% | 7.37% |
| `2026Q2` | 10.80% | 12.33% | +153.6 bps | 7.00% | 1.27% | 15.24% | 12.11% |
| `2026Q3` | 18.70% | 38.25% | +1954.5 bps | 11.40% | 5.20% | 48.18% | 36.97% |

### 3. Breaches & Committee Routing (`2026Q2` & `2026Q3`)
- **`2026Q2 -> AMBER`:** Breached `PSI` (`0.1217`), `HL_p` (`0.0128`), `PD_ODR_Gap` (`+153.6 bps`), and `Override_Rate` (`7.00%`). Routed to 2LoD targeted deep-dive and tightened override approvals.
- **`2026Q3 -> RED`:** Breached `PSI` (`0.6086`), `Max_CSI` (`0.3611` on `dti_foir`), `AUC` (`0.7083`), `Gini_Drop` (`0.2113`), `HL_p` (`0.0000`), `PD_ODR_Gap` (`+1954.5 bps`), `Override_Rate` (`11.40%`), and `HighRisk_Upgrade_Rate` (`5.20%`). Escalated to **Model Risk Committee (MRC)** within 5 business days to cap high-risk overrides and trigger scorecard redevelopment.

---

## Documentation, SQL & Test Links
- [Executive Case Brief & MRM Charter](docs/case-brief.md) — Validation pillars, SR 26-2 vs. SR 11-7 supervisory framing, materiality tiers, override escalation, and vendor review checklist.
- [MRM Validation Memo Template](docs/mrm-validation-memo-template.md) — Audit-ready template covering conceptual soundness, outcomes analysis, findings register, and remediation SLAs.
- [ANSI SQL Monitoring Mart](sql/model_monitoring_mart.sql) — Vendor-neutral CTE queries for cohort summaries, feature drift buckets, Hosmer-Lemeshow deciles, and override outcomes.
- [Governance Engine](src/governance_engine.py) — Modular Python implementation with dual `numpy`/`pandas`/`scikit-learn` + pure-Python fallback.
- [Automated Test Suite](tests/test_governance_engine.py) — `pytest` suite covering determinism, PSI/CSI non-negativity, metric bounds, HL buckets, RAG tiering, dual-backend parity, and SQLite SQL parity.
- [Repository Invariants (`AGENTS.md`)](AGENTS.md) & [CI Workflow (`.github/workflows/ci.yml`)](.github/workflows/ci.yml).
