# Executive Case Brief — Model Monitoring & Risk Governance Charter

**Author:** Devendra Singh Rajawat (`devendrasinghr284`)  
**Practice:** Pinkraj Dev Consultancy Services Pvt. Ltd.  
**Regulatory Scope:** SR 26-2 (April 2026, superseding SR 11-7) · Basel IRB / BCBS `d350` Auditability · Credit Risk MRM

---

## 1. Supervisory Context & Regulatory Framing (SR 26-2 & Basel Alignment)

In **April 2026**, U.S. federal banking agencies (Federal Reserve, OCC, and FDIC) issued **SR 26-2 (*Revised Guidance on Model Risk Management*)**, formally superseding **SR 11-7** after 15 years. While **SR 11-7** established the foundational three-pillar architecture for quantitative model oversight, **SR 26-2** modernizes supervisory expectations around four operational shifts:

1. **Risk-Based, Proportional Materiality:** Institutions are expected to focus intensive validation cycles on genuinely material quantitative models rather than applying uniform, "all-or-nothing" documentation burdens to low-impact tools.
2. **Narrower Model Perimeter & Institutional Applicability:** Supervisory focus under SR 26-2 is oriented toward banking institutions above **\$30 billion** in total assets (and smaller firms with complex model footprints), while narrowing the formal definition of a "model" to exclude basic spreadsheet arithmetic and simple deterministic rules-based calculators.
3. **Generative & Agentic AI Scope Separation:** Generative AI and agentic AI systems are explicitly excluded from SR 26-2's formal model definition and are instead governed through parallel internal AI governance, human-in-the-loop, and conduct controls.
4. **Enduring Validation Rigor for Credit & Capital Models:** For traditional credit underwriting scorecards, behavioral PD/LGD/EAD models, and IFRS 9 / Basel IRB frameworks, **internal validation rigor, override tracking, ongoing monitoring, and Basel-style auditability remain non-negotiable**.

This repository operationalizes a production-grade monitoring and governance engine anchored in the **three enduring MRM validation pillars**, pairing quantitative stability/outcomes diagnostics (`PSI`, `CSI`, `AUC-ROC`, `Gini`, `KS`, `Brier`, `Hosmer-Lemeshow`, and `Override Rate`) with enforceable committee escalation workflows.

---

## 2. The Three MRM Validation Pillars

| Validation Pillar | Core Objective | Engine & Governance Artifacts |
| :--- | :--- | :--- |
| **1. Conceptual Soundness & Model Design** | Verify economic intuition, target definition, variable selection, segmentation (`Retail_Unsecured`, `Retail_Secured`, `SME_WorkingCap`), assumptions, limitations, and challenger benchmarking. | Frozen scorecard logit specification in `src/governance_engine.py`; assumptions & challenger review in `docs/mrm-validation-memo-template.md`. |
| **2. Ongoing Monitoring & Outcomes Analysis** | Detect covariate shift, rank-ordering decay, miscalibration, outlier concentrations, and adverse override behavior on matured vintages (`vintage_matured = 1`). | `PSI` & feature-level `CSI`; `AUC-ROC`, `Gini`, `KS`; `Brier score`, `PD vs ODR` bps gap, `Hosmer-Lemeshow` decile table; `sql/model_monitoring_mart.sql`. |
| **3. Governance, Roles/Independence & Third-Party Controls** | Maintain independent 2LoD challenge, transparent `GREEN`/`AMBER`/`RED` escalation SLAs, model inventory hygiene, and vendor/bureau model accountability. | Validation Charter, Materiality Tiers, Override Escalation Workflow, and Vendor Checklist (Sections 3–6 below); JSON/CSV audit packs in `data/`. |

---

## 3. Validation Charter & Three Lines of Defense (3LoD)

### Charter Mandate
The Model Risk Management (MRM) Charter establishes an enterprise-wide mandate that **no material credit, capital, or pricing model enters production or undergoes material parameter recalibration without independent validation sign-off** (or documented time-bound conditional approval from the Model Risk Committee).

### Roles, Reporting Lines & Independence
- **First Line of Defense (1LoD — Model Owners & Quantitative Developers):**
  - Owns model development, developmental data lineage, implementation testing, ongoing production monitoring execution, override logging, and timely remediation of validation findings.
  - Strictly prohibited from performing independent validation of models they build, calibrate, or commercially sponsor.
- **Second Line of Defense (2LoD — Independent Model Validation & MRM Function):**
  - Reports independently to the Chief Risk Officer (CRO) / Risk Committee, completely segregated from business P&L and credit origination targets.
  - Conducts pre-implementation validation, periodic materiality-based re-validation, threshold calibration (`GovernanceThresholds`), independent SQL/Python parity replication, and Model Risk Committee (MRC) escalation.
- **Third Line of Defense (3LoD — Internal Audit):**
  - Evaluates MRM policy adherence, charter compliance, 2LoD independence, inventory completeness, and timely closure of overdue validation findings.

---

## 4. SR 26-2 Materiality Tiering Framework

Under SR 26-2 proportionality, every registered model in the Model Inventory is assigned a **Materiality Tier** across exposure footprint, autonomous decision authority, and regulatory/financial reporting impact:

| Tier | Classification Criteria | Validation Cycle & Depth | Monitoring Cadence | Approval Authority |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (High Materiality)** | Drives Basel IRB/capital RWA, IFRS 9 ECL provisioning, regulatory stress testing, or automated credit decisions exceeding portfolio concentration limits. | Full initial + **annual** comprehensive validation (full replication, challenger model, sensitivity & HL calibration). | **Monthly / Quarterly** automated RAG scorecard (`data/governance_audit_pack.json`). | **Model Risk Committee (MRC)** |
| **Tier 2 (Medium Materiality)** | Behavioral monitoring, risk-based pricing overlays, collection scorecards, or sub-portfolios with human-in-the-loop credit underwriting. | Full initial + **biennial (24-month)** validation (focused outcomes analysis & drift review). | **Quarterly** monitoring pack with automated breach alerts. | **Head of MRM & CRO Delegate** |
| **Tier 3 (Low / Immaterial)** | Exploratory benchmarks, ancillary segmentation aids, or narrow-scope tools below exposure thresholds (and deterministic EUCs scoped out under SR 26-2). | Streamlined conceptual review + **triennial** attestation or material-change trigger check. | **Semi-annual / Annual** inventory & outcome spot check. | **Lead Model Validator** |

---

## 5. Automated RAG Governance Thresholds & Override Escalation Workflow

### A. Quantitative Monitoring Thresholds (`GovernanceThresholds`)

| Control Dimension | Metric | `GREEN` (BAU) | `AMBER` (Watch / Deep-Dive) | `RED` (MRC Escalation / Freeze) |
| :--- | :--- | :--- | :--- | :--- |
| **Population Stability** | `PSI` (10 baseline bins) | `< 0.10` | `0.10 <= PSI < 0.25` | `>= 0.25` |
| **Feature Stability** | `Max CSI` across 5 features | `< 0.10` | `0.10 <= CSI < 0.25` | `>= 0.25` |
| **Discrimination** | `AUC-ROC` / `KS` | `AUC >= 0.73`, `KS >= 0.32` | `0.68 <= AUC < 0.73` or `0.25 <= KS < 0.32` | `AUC < 0.68` or `KS < 0.25` |
| **Rank Decay** | `Gini Drop vs Baseline` | `< 0.04` | `0.04 <= Drop < 0.08` | `>= 0.08` |
| **Calibration** | `HL p-value` / `|PD - ODR| bps` | `p >= 0.05` & `Gap < 100 bps` | `0.01 <= p < 0.05` or `100-199 bps` | `p < 0.01` or `>= 200 bps` |
| **Override Discipline** | `Total Override Rate` | `< 5.0%` | `5.0% <= Rate < 10.0%` | `>= 10.0%` |
| **High-Risk Exceptions** | `DECLINE -> APPROVE Rate` | `< 1.5%` | `1.5% <= Rate < 3.0%` | `>= 3.0%` |

### B. Override & Exception Escalation Workflow

```text
1LoD Credit Underwriter / Channel
   │  (Overrides model_decision -> final_decision + mandatory reason_code)
   ▼
Automated Governance Mart (sql/model_monitoring_mart.sql)
   │  (Evaluates total override_rate, high_risk_upgrade_rate, & matured overridden_odr)
   ├──► GREEN (< 5.0% total, < 1.5% high-risk) ──► BAU quarterly log to MRM
   ├──► AMBER (5.0%-9.99% or 1.5%-2.99%)       ──► 2LoD targeted review within 15 business days;
   │                                                require Senior Credit Officer dual sign-off
   └──► RED   (>= 10.0% or >= 3.0% high-risk)  ──► Mandatory MRC escalation within 5 business days;
                                                    freeze policy exceptions & trigger scorecard recalibration
```

**Outcomes Back-Testing Rule:** 2LoD validation explicitly compares `overridden_odr` against `non_overridden_odr` and `avg_predicted_pd` (`override_outcomes_summary.csv`). If human upgrades (`DECLINE -> APPROVE`) exhibit default rates materially exceeding model predictions over two consecutive quarters, exception authority is suspended until underwriting criteria are re-anchored.

---

## 6. Third-Party / Vendor Model Review Checklist

When credit bureau scores, vendor-hosted ML underwriting engines, or external fraud/PD modules are deployed, 2LoD MRM enforces six mandatory controls prior to approval and annually thereafter:

- [ ] **Contractual Audit & Disclosure Rights:** Vendor contract guarantees access to developmental methodology whitepapers, feature definitions, training-window vintage dates, and regulatory examination support under NDA.
- [ ] **Conceptual Soundness & Proxy Transparency:** Even where weights are proprietary, vendor supplies variable-importance rankings, monotonic trend tests, excluded prohibited attributes, and sensitivity bounds.
- [ ] **Local Portfolio Back-Testing & Calibration:** 1LoD/2LoD validates vendor outputs on internal institution data (`PSI`, `CSI`, `AUC/Gini/KS`, and local `Hosmer-Lemeshow` PD calibration) rather than relying solely on vendor generic bureau benchmarks.
- [ ] **Data Pipeline & Feature Lineage Controls:** Automated ingestion checks verify identical missing-value imputation, bureau pull recency, and schema parity between vendor test harnesses and production APIs.
- [ ] **Vendor Change & Drift Notification SLAs:** Vendor must provide >= 60 days advance notice before score version updates, feature re-mappings, or silent model retrains, triggering formal bank change-control review.
- [ ] **Contingency & Exit Plan:** An internally owned challenger scorecard or conservative rule-based fallback (`Tier 1` business continuity plan) is maintained and tested annually in case of vendor outage, contract termination, or material `RED` performance failure.
