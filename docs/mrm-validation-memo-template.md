# Model Risk Management (MRM) — Independent Validation Memorandum Template

> **Document Control:** Audit-Ready Validation Template · Pinkraj Dev Consultancy Services Pvt. Ltd.  
> **Supervisory Alignment:** SR 26-2 (April 2026, superseding SR 11-7) · Basel IRB / BCBS `d350` Internal Auditability Standards

---

## 1. Model Identification & Engagement Metadata

| Field | Value / Entry |
| :--- | :--- |
| **Model Name & Inventory ID** | `[e.g., Retail & SME Credit Origination Scorecard — MRM-CR-2026-01]` |
| **Model Version & Effective Date** | `[e.g., v1.0.0 / 2026-12-31]` |
| **Validation Type** | `[ ] Initial Pre-Implementation` · `[ ] Periodic Annual` · `[ ] Triggered Ad-Hoc (RED Breach)` |
| **SR 26-2 Scope & Materiality Tier** | `[ ] Tier 1 (High)` · `[ ] Tier 2 (Medium)` · `[ ] Tier 3 (Low)` · `[ ] Parallel AI Governance (GenAI/Agentic)` |
| **1LoD Model Owner / Sponsor** | `[Name, Title, Business Unit]` |
| **2LoD Lead Validator / Reviewer** | `[Name, Title, Independent Model Risk Management]` |
| **Target Portfolio Segments** | `[e.g., Retail_Unsecured, Retail_Secured, SME_WorkingCap]` |
| **Vendor / Third-Party Involvement** | `[ ] In-House Developed` · `[ ] Hybrid (Internal + Bureau)` · `[ ] Third-Party Vendor` |

---

## 2. Executive Summary & Overall Validation Opinion

**Overall Validation Opinion:** `[ ] APPROVED` · `[ ] APPROVED WITH CONDITIONS` · `[ ] RESTRICTED / ESCALATED TO MRC` · `[ ] REJECTED`

**Executive Synthesis:**  
Summarize the validation scope, developmental vs. out-of-time/monitoring sample periods (`[e.g., 2025H1 Baseline vs. 2026Q1-2026Q3 Current]`), headline scorecard telemetry (`PSI`, `Max CSI`, `AUC/Gini`, `KS`, `Brier`, `Hosmer-Lemeshow p-value`, `Override Rate`), and critical remediation conditions required for ongoing production use.

---

## 3. Pillar 1 — Conceptual Soundness & Model Design Assessment

### 3.1 Theoretical Foundation & Target Alignment
- **Model Objective & Decision Use:** `[Document PD prediction horizon (e.g., 12M default), cutoffs (APPROVE < 5%, REFER 5-14%, DECLINE >= 14%), and downstream capital/pricing links.]`
- **Segmentation Rationale:** `[Assess homogeneity of Retail_Unsecured, Retail_Secured, and SME_WorkingCap risk drivers and appropriateness of shared vs. segmented intercepts/slopes.]`
- **Feature Selection & Monotonicity:** `[Verify economic intuition for bureau_score (-), dti_foir (+), ltv_ratio (+), utilization_pct (+), and delinq_12m_cnt (+).]`

### 3.2 Key Assumptions & Limitations Register

| ID | Assumption / Model Limitation | Materiality Impact | Compensating Control / Monitoring Trigger |
| :--- | :--- | :--- | :--- |
| `A-01` | Stationary macro/underwriting channel relationship assumed by frozen scorecard weights. | High during rapid credit expansion or macro shock. | Monthly/quarterly `PSI`, `Max CSI`, and `HL` calibration monitoring. |
| `A-02` | Unmatured recent vintages (`vintage_matured = 0`) excluded from default outcomes back-testing. | Delays empirical detection of recent origination deterioration. | Pair immediate `PSI`/`CSI`/`Override Rate` alerts with early-MOB EWS triggers. |
| `A-03` | `[Add engagement-specific assumption or data proxy limitation]` | `[High / Medium / Low]` | `[Specify compensating control]` |

### 3.3 Challenger Model & Benchmark Comparison
- **Benchmark Methodology:** `[Compare champion logistic scorecard against regularized / tree-based challenger AUC, Gini, KS, and calibration stability.]`
- **Conclusion:** `[Satisfactory / Material Gap Identified]`

---

## 4. Pillar 2 — Ongoing Monitoring & Outcomes Analysis

### 4.1 Population & Characteristic Stability (`PSI` & `CSI`)
- **Methodology:** 10 baseline-anchored quantile bins (`2025H1`) with `1e-6` epsilon smoothing (`GREEN < 0.10`, `AMBER 0.10-0.25`, `RED >= 0.25`).
- **Observed Results Summary:** `[Insert cohort PSI and top drifting CSI features from data/monitoring_scorecard.csv and data/feature_drift_csi.csv.]`

### 4.2 Discrimination Power (`AUC-ROC`, `Gini`, `KS`)
- **Matured Sample Coverage:** `[Confirm exact matured sample count where vintage_matured = 1 and actual_default IS NOT NULL.]`
- **Rank-Ordering Assessment:** `[Evaluate baseline-to-current Gini drop and absolute AUC/KS floors against GovernanceThresholds.]`

### 4.3 Calibration & Goodness-of-Fit (`Brier`, `PD vs ODR`, `Hosmer-Lemeshow`)
- **Decile Calibration Inspection:** `[Review decile observed vs. expected defaults from data/calibration_buckets.csv, Brier score trend, PD-ODR gap in bps, and HL chi-square p-value.]`
- **Calibration Verdict:** `[Well-Calibrated / Systematic Under-Prediction / Systematic Over-Prediction]`

### 4.4 Outlier Checks, Sensitivity & Override Outcomes Analysis
- **Outlier & Boundary Checks:** `[Document feature winsorization/clamping behavior, extreme PD tails, and missing-data rates.]`
- **Override & Exception Review:** `[Compare total override rate, high-risk upgrade rate (DECLINE -> APPROVE), and matured overridden_odr vs. non_overridden_odr from data/override_exception_summary.csv.]`

---

## 5. Pillar 3 — Governance, Implementation Controls & Vendor Oversight

- [ ] **Implementation Parity:** Production scoring outputs match independent 2LoD Python (`src/governance_engine.py`) and ANSI SQL (`sql/model_monitoring_mart.sql`) replication within `1e-9` tolerance.
- [ ] **Seed & Audit Reproducibility:** Monitoring pipelines execute offline with explicit deterministic seeds and archive immutable CSV/JSON audit packs (`data/governance_audit_pack.json`).
- [ ] **Change Control & Access Governance:** Model coefficients and decision thresholds are version-controlled under dual 1LoD/2LoD approval.
- [ ] **Third-Party / Vendor Controls (if applicable):** Contractual audit rights, local calibration back-testing, change-notice SLA, and contingency exit plan verified.

---

## 6. Validation Findings Register & Remediation SLAs

| Finding ID | Pillar | Severity | Finding Description & Root Cause | Management Action Plan | Remediation SLA | Target Due Date | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `F-01` | Pillar 2 | `Critical` | `[e.g., Cohort 2026Q3 breached RED PSI, Gini decay, HL calibration, and override rate thresholds]` | `[Freeze high-risk exceptions; recalibrate intercept/weights]` | **30 Days** (MRC escalation <= 5 BD) | `[YYYY-MM-DD]` | `Open` |
| `F-02` | Pillar 2 | `High` | `[e.g., Elevated DECLINE -> APPROVE override default rate]` | `[Restrict exception authority to Senior Credit Committee]` | **60 Days** | `[YYYY-MM-DD]` | `Open` |
| `F-03` | Pillar 1 | `Moderate` | `[e.g., Unmodeled channel/macro drift sensitivity]` | `[Add channel-level vintage segmentation in next release]` | **90 Days** | `[YYYY-MM-DD]` | `Open` |
| `F-04` | Pillar 3 | `Low` | `[e.g., Documentation alignment to SR 26-2 materiality register]` | `[Update model inventory metadata]` | **180 Days** | `[YYYY-MM-DD]` | `Closed` |

### Standard Severity SLA Schedule
- **Critical:** Mandatory MRC notification within **5 business days**; interim compensating control or model freeze within **10 business days**; full remediation within **30 calendar days**.
- **High:** Management remediation plan due within **15 business days**; full closure & 2LoD re-testing within **60 calendar days**.
- **Moderate:** Closure & evidence submission within **90 calendar days**.
- **Low:** Closure within **180 calendar days** or next scheduled release cycle.

---

## 7. Formal Validation Sign-Off

| Role | Name & Title | Decision / Attestation | Signature / Date |
| :--- | :--- | :--- | :--- |
| **1LoD Model Owner** | `[Name, Title]` | `Acknowledge findings & commit to SLA dates` | `[YYYY-MM-DD]` |
| **2LoD Lead Validator** | `[Name, Title]` | `Independent validation complete` | `[YYYY-MM-DD]` |
| **Head of MRM / MRC Chair** | `[Name, Title]` | `Approve / Conditional / Escalate` | `[YYYY-MM-DD]` |
