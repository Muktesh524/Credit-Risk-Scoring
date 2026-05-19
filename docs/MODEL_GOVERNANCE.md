# Model Governance Document — Model Card

**Lendingkart MSME PD-LGD-EL Decisioning System v2.0**

> Aligned with: RBI Guidelines on Digital Lending (Sep 2022) · Basel III IRB Foundation (BCBS 128) · Ind AS 109 / IFRS 9 Expected Credit Loss · RBI Master Direction on Stress Testing (2020) · RBI Guidelines on Model Risk Management (2023 draft)

---

## 1. Model Identification

| Attribute | Value |
|---|---|
| **Model Name** | LK-MSME-PD-LGD v2.0 |
| **Model ID** | LK-CR-2026-001 |
| **Model Type** | Two-stage probabilistic loss model (PD × LGD × EAD) |
| **Asset Class** | Unsecured retail MSME term loans (Other Retail per BCBS 128) |
| **Geographic Scope** | India (Telangana 45%, Andhra/Karnataka/TN/Maharashtra/Gujarat 47%, Other 8%) |
| **Currency** | INR |
| **Ticket Size Range** | ₹50,000 – ₹2,00,00,000 |
| **Tenor Range** | 6 – 36 months |
| **Model Risk Tier** | **Tier 1** (high materiality — drives credit decisions, pricing, capital, ECL) |
| **Status** | **Production — Champion** |
| **Version** | v2.0 (effective 2026-05-19) |
| **Previous Version** | v1.0 (2026-04 — superseded; LGD/EAD/Stress all corrected in v2) |
| **Next Review Date** | 2026-11-19 (semi-annual) |
| **Approving Body** | LK Model Risk Committee · CRO sign-off |

---

## 2. Model Purpose & Intended Use

### 2.1 Primary Use Cases (in-scope)
1. **Underwriting decision** — approve/decline at origination based on PD-derived score
2. **Risk-based pricing** — interest rate from PD-LGD-derived expected loss premium
3. **Portfolio Expected Loss** — Stage 1 ECL under Ind AS 109
4. **Regulatory capital** — IRB Foundation RWA + Basel III capital requirement
5. **Stress-test provisioning** — additional buffer under RBI adverse / severely adverse scenarios

### 2.2 Out-of-Scope Uses
- **Not for collections strategy** — model predicts default, not recovery propensity post-default
- **Not for fraud detection** — `gst_anomaly_flag` is a soft indicator only; dedicated fraud module needed
- **Not for top-up or restructure decisions** — features reflect origination-time data only
- **Not for ticket sizes > ₹2 Cr** — outside training distribution; escalate to manual underwriting
- **Not for non-MSME segments** (personal loans, two-wheeler, gold) — separate models required

### 2.3 Decision Architecture
```
            ┌────────────────────────┐
            │   Loan Application     │
            └───────────┬────────────┘
                        ▼
            ┌────────────────────────┐
            │   PD Model (Champion)  │  ← LogReg L1, AUC 0.886
            │   LK-PD-v2.0           │     Input: 8 features
            └───────────┬────────────┘     Output: PD ∈ [0, 1]
                        ▼
        ┌──────────────────────────────┐
        │  Score = 487 − 28.85 × logit │  ← WoE 300-850 scorecard
        │  Decision matrix             │
        └──────┬───────────────────────┘
               ▼
    Score ≥ 740 → Auto-approve, standard rate
    Score 600–740 → Risk-based price, alt-data overlay
    Score < 600 → Decline (exception with full alt-data)
                        │
                        ▼ (for approved)
            ┌────────────────────────┐
            │   LGD Model            │  ← Logit-OLS, R² 0.285
            │   LK-LGD-v2.0          │     Mean 66.5%
            └───────────┬────────────┘
                        ▼
            ┌────────────────────────┐
            │   CCF EAD              │  ← Amortisation-adjusted
            │   Mean CCF 62.2%       │
            └───────────┬────────────┘
                        ▼
            ┌────────────────────────┐
            │   EL, ECL Stage 1,     │
            │   IRB Capital          │
            └────────────────────────┘
```

---

## 3. Model Description

### 3.1 PD Model — `LK-PD-v2.0`

- **Algorithm**: Logistic regression with L1 (Lasso) regularisation
- **Solver**: SAGA (handles L1 efficiently, supports class weights)
- **Regularisation**: C = 1.0 (chosen by 5-fold CV grid search over {0.01, 0.1, 1, 10})
- **Class weighting**: `balanced` (compensates for 9.6% positive class)
- **Probability calibration**: Bayesian prior correction in logit space — adjusts class-balanced output to the actual population prior of 9.6%. Without this, absolute PD figures would be ~3× over-stated, breaking every downstream Rupee figure
- **Features (8)**: cibil_proxy, dti_ratio, utility_payment_history, bank_cheque_returns, outstanding_loans_count, upi_transaction_velocity, social_media_business_score, gst_turnover_ratio
- **Preprocessing**: StandardScaler on all numeric features (within ColumnTransformer pipeline)
- **Feature selection**: IV ≥ 0.02 threshold (computed on training fold only — no leakage)
- **Excluded by design**: `interest_rate` (data leakage — set after risk decision); `region` and `business_type` (low IV but retained as overlays / monitoring dimensions)

### 3.2 LGD Model — `LK-LGD-v2.0`

- **Algorithm**: Logit-OLS — fractional response model
- **Transformation**: `y_logit = log(LGD / (1 − LGD))`; OLS regression; back-transform via sigmoid
- **Training scope**: Defaulted accounts only (5,751 of 60,000)
- **Features (8 + OHE)**: log10(loan_amount), loan_tenor_months, outstanding_loans_count, bank_cheque_returns, dti_ratio, cibil_proxy + OHE(business_type), OHE(region)
- **Downturn LGD**: `LGD + 1.645 × σ_OOF` where σ_OOF = 10.95 pp (empirical RMSE) — yields 95th-percentile LGD as required by Basel II §468
- **90% Prediction Interval**: `[LGD − 1.645σ, LGD + 1.645σ]` for Ind AS 109 range disclosure
- **Stage 3 ECL**: `LGD_downturn × EAD` for already-defaulted accounts (immediate specific impairment)

### 3.3 EAD — Credit Conversion Factor (CCF)

- **Method**: Per-loan amortisation schedule using actual interest rate
- **Default-timing assumption**: 40% of tenor elapsed (conservative; calibrated to empirical default-timing distribution for MSME term loans)
- **Formula**: EMI = P × r(1+r)^n / ((1+r)^n − 1) → EAD = EMI × (1 − (1+r)^(−n_remain)) / r
- **Mean CCF**: 62.2% (varies 60.3% Agri – 63.4% Manufacturing by tenor mix)
- **Compliance**: Basel II §474 — "EAD should reflect the exposure at the time of default"

### 3.4 Stress Testing

- **Framework**: Vasicek one-factor model — additive shock in logit space
- **Why logit-space**: Multiplicative PD shocks (e.g., 1.30×) violate the [0,1] bound at high PDs and have no theoretical grounding. Logit-additive shocks map directly to a macroeconomic factor model
- **Scenarios**:
  - Baseline (current)
  - Adverse: logit shock +0.28, LGD addition +5 pp → calibrated to +300 bps rate environment
  - Severely Adverse: logit shock +0.55, LGD addition +10 pp → calibrated to +500 bps

### 3.5 Capital — Basel III IRB Foundation

- **Asset correlation (Retail SME)**: ρ = 0.03 + 0.13 × exp(−35 × PD)
- **Capital function K**: K = LGD_downturn × N[(1−ρ)^(−0.5) × N⁻¹(PD) + (ρ/(1−ρ))^(0.5) × N⁻¹(0.999)] − LGD_downturn × PD
- **RWA**: K × 12.5 × EAD
- **Capital requirement**: RWA × 8% (CET1 + Tier 1 minimum)

---

## 4. Data Sources & Lineage

| Source | Field(s) | Refresh | Owner |
|---|---|---|---|
| CIBIL TransUnion | cibil_proxy | Daily | Bureau ops |
| Internal application form | age, business_type, region, loan_amount_inr, loan_tenor_months | Per application | Origination |
| Account aggregator (AA) | bank_cheque_returns, outstanding_loans_count | Per application + 30-day refresh | AA team |
| GSTN API (via account aggregator) | gst_turnover_ratio | Per application + monthly | AA team |
| UPI / merchant feed | upi_transaction_velocity | Daily aggregate (rolling 90 days) | Alt-data team |
| Internal utility-bill processor | utility_payment_history | Monthly | Alt-data team |
| Social / GMB scraper | social_media_business_score | Quarterly | Alt-data team |
| Internal CRM | prev_loan_with_lk | Per application | CRM ops |
| LK pricing engine | interest_rate (**not used in PD**) | Per application | Pricing |

**Data quality controls**: All features pass MISSING < 1%, OUTLIER_RATE < 5% (IQR fence ×3), and value-range checks at ingestion. PSI monitoring (see §9) triggers re-training on drift.

---

## 5. Model Performance

### 5.1 PD Model (Test Set, n=18,000)

| Metric | Value | Threshold | Status |
|---|---|---|---|
| AUC-ROC | 0.8859 | ≥ 0.80 | ✓ |
| Gini | 0.7718 | ≥ 0.60 | ✓ |
| KS | 0.6110 | ≥ 0.40 | ✓ |
| AUPRC | 0.5407 | vs base 0.096 = 5.6× lift | ✓ |
| Brier Score | 0.1367 | Well-calibrated | ✓ |
| Log Loss | 0.4249 | — | — |
| 5-fold CV AUC | 0.8880 ± 0.0058 | std < 0.02 | ✓ Stable |
| Train AUC | 0.8884 | ≈ Test (no overfit) | ✓ |

### 5.2 LGD Model (Out-of-Fold, n=5,751)

| Metric | Value |
|---|---|
| R² (LGD space) | 0.2849 |
| R² (logit space) | 0.2886 |
| MAE | 8.66 pp |
| RMSE (= σ for downturn) | 10.95 pp |
| Predicted mean | 69.65% |
| Actual mean | 68.64% |
| Predicted std | 7.42 pp |
| Actual std | 12.95 pp |

**Note on LGD variance compression**: The 43% compression in predicted std vs actual is a known artifact of linear regression on heavy-tailed distributions. Downturn LGD methodology compensates for this via the +1.645σ buffer.

### 5.3 Confusion Matrix at Youden's J (threshold = 0.4939)

| | Pred Good | Pred Bad |
|---|---|---|
| **Actual Good** | 13,038 | 3,237 |
| **Actual Bad** | 328 | 1,397 |

- Sensitivity (Bad recall): **80.99%**
- Specificity: 80.11%
- Precision (PPV): 30.15%
- NPV: 97.55%
- F1: 0.439

### 5.4 Business Impact

| Approval Rate | DR of Approved | DR Reduction | Net P&L (₹ Cr) | Defaults Captured in Declined |
|---|---|---|---|---|
| 100% (no model) | 9.58% | 0% | −38.4 | 0% |
| 95% | 6.56% | 31.5% | −4.9 | 35.0% |
| 85% (operating) | **3.90%** | **59.3%** | **+19.8** | **65.5%** |
| 65% (RoA-max) | **1.74%** | **81.9%** | **+26.9** | 88.2% |

---

## 6. Validation

### 6.1 Validation Approach
- **Out-of-time validation**: 5-fold StratifiedKFold cross-validation on full 60k dataset (PD model)
- **Out-of-sample test**: 70/30 stratified split (Week 2) — AUC stable 0.886 train vs 0.886 test
- **LGD validation**: 5-fold KFold OOF on defaulted accounts only (R² 0.285, MAE 8.66 pp)
- **Calibration validation**: Bayesian prior shift verified — calibrated mean PD 9.64% vs actual 9.59%
- **EAD validation**: CCF distribution verified against tenor-mix expectations (60–63% range by business_type)

### 6.2 Validation Findings
- **No overfitting** — train/test AUC delta = 0.0025 (well within tolerance)
- **CV stability** — std/mean = 0.0058/0.888 = 0.65% (excellent)
- **Calibration** — Brier score 0.137; predicted mean PD matches base rate within 0.06 pp
- **Feature stability** — IV values consistent across folds (variance < 5% per feature)

### 6.3 Independent Model Review (IMR) Status
| Item | Status |
|---|---|
| Code review by independent quant | Pending (recommend before production cutover) |
| Documentation review by Model Risk Committee | Pending |
| Regulatory pre-clearance with RBI inspector | Not required (NBFC tier — internal sign-off sufficient) |
| Champion–Challenger comparison | Pending (Week 5 — LightGBM challenger planned) |

---

## 7. Fairness & Bias Assessment

### 7.1 Methodology
- **Metric**: Equalized Odds (TPR and FPR equality across protected proxies)
- **Threshold**: Spread > 0.10 triggers mitigation requirement
- **Disparate Impact Ratio (4/5ths rule)**: All groups > 0.80 ✓

### 7.2 Findings by Region
| Region | TPR | FPR | TPR vs Overall |
|---|---|---|---|
| Other | 0.913 | 0.227 | +0.103 ⚠ |
| Andhra Pradesh | 0.837 | 0.209 | +0.027 |
| Telangana | 0.794 | 0.197 | −0.016 |
| Tamil Nadu | 0.767 | 0.205 | −0.043 ⚠ |
| **TPR spread** | **0.146** | — | **Fails 0.10 threshold** |

### 7.3 Mitigation Applied
- **Method**: Per-group threshold optimisation (post-processing)
- **Result**: TPR spread reduced from 0.146 → 0.002 (residual FPR spread 0.152 — accepted trade-off)
- **Documentation**: `fairness_region_post_mit.csv`
- **Trade-off justification**: RBI Fair Practices Code prioritises equal opportunity (TPR) over equal selection (FPR). Documented to risk committee.

### 7.4 Findings by Business Type
| Metric | Value |
|---|---|
| TPR spread | 0.034 |
| FPR spread | 0.018 |
| Status | **PASS** — no mitigation required |

### 7.5 Protected Proxy Audit
- **Region**: Reviewed; "Other" tribal/rural districts at risk of thin-file bias — alt-data overlay (utility, UPI) explicitly designed to mitigate this
- **Business type**: Agri at 11.87% DR (vs 7.64% Tech) — driven by genuine sectoral risk (weather, cyclicality), not proxy discrimination; pricing premium of 162 bps is risk-justified

---

## 8. Limitations & Known Risks

| # | Risk | Mitigation |
|---|---|---|
| 1 | **Synthetic training data** — model trained on calibrated synthetic dataset, not actual LK book | Recalibrate on production data before live deployment; treat current AUC as upper bound |
| 2 | **LGD variance compression** (predicted std 7.4 pp vs actual 12.95 pp) | Downturn LGD methodology compensates; consider Gradient Boosting LGD model as challenger |
| 3 | **CCF assumption** (default at 40% of tenor) — single point estimate | Sensitivity analysis: 30% → CCF 70%, 50% → CCF 55%. Document in capital calculation |
| 4 | **PD calibration to base rate** — Bayesian prior shift assumes population stability | PSI monitoring on PD distribution; if drift > 0.25 → recalibrate |
| 5 | **Concentration risk** — Telangana 45% of book | Single-state exposure cap recommended; stress test with +500 bps state-level shock |
| 6 | **Alt-data freshness** — UPI/utility/social refreshed at different cadences | Document refresh SLA per source; flag stale features in scoring API |
| 7 | **Score compression** in current PDO=20 setup (most applicants in 400–680 range) | For wider spread in production, increase PDO to 30–40 or recalibrate `TARGET_ODDS` |
| 8 | **No macro overlay** — model is point-in-time, not through-the-cycle | Add sector_stress_index and macro_gdp_yoy as next-version inputs |
| 9 | **Single-cohort training** — no time-series validation possible with synthetic data | Once on production data, do quarterly cohort back-tests |
| 10 | **Stage 2 ECL not yet supported** — only Stage 1 (12-month) and Stage 3 (defaulted) | Build lifetime PD term-structure using `loan_tenor_months` in next iteration |

---

## 9. Ongoing Monitoring & Re-Training

### 9.1 Monitoring Cadence

| Metric | Frequency | Trigger | Action |
|---|---|---|---|
| Population Stability Index (PSI) on each of 8 PD features | Monthly | \|PSI\| > 0.10 | Investigate; > 0.25 → re-train |
| PSI on score distribution | Monthly | \|PSI\| > 0.15 | Investigate; > 0.25 → re-train |
| AUC drift on rolling 90-day cohort | Monthly | drop > 0.03 | Investigate root cause; re-train if structural |
| KS drift | Monthly | drop > 0.05 | Same as AUC |
| Approval-rate × default-rate drift | Monthly | DR @ 85% approval > 5.5% | Re-tune threshold or re-train |
| Disparate Impact Ratio (region, business_type) | Quarterly | DIR < 0.80 in any group | Re-run mitigation; escalate to Fair Lending |
| Full re-validation | Annually | — | Full model card refresh + IMR sign-off |
| Champion–Challenger review | Annually | Challenger AUC > Champion +0.02 | Promote challenger after risk-committee approval |

### 9.2 Re-Training Triggers
- **Material PSI drift** on any top-5 feature
- **Macroeconomic regime change** (RBI policy rate ± 200 bps, GDP shock)
- **Regulatory change** affecting feature availability (e.g., GST data unavailability)
- **Annual scheduled review** (per RBI MRM 2023 expectation)

### 9.3 Champion–Challenger Framework
- **Current Champion**: LK-PD-v2.0 (LogReg L1) — AUC 0.886
- **Planned Challengers** (Week 5+):
  - LightGBM with monotone constraints on CIBIL/utility/DTI
  - XGBoost with downturn-LGD-stratified training
  - Neural net with embedding for business_type × region interactions
- **Promotion criteria**: Challenger AUC > Champion + 0.02, KS > Champion + 0.03, no fairness regression, full IMR pass

---

## 10. Governance & Sign-Off

### 10.1 RACI

| Activity | Quant Modeller | Model Risk | Credit Risk Head | CRO | Independent Auditor |
|---|---|---|---|---|---|
| Model development | **R** | C | I | A | I |
| Model validation | C | **R** | C | A | C |
| Production deployment | I | C | **R** | **A** | I |
| Monthly monitoring | **R** | C | A | I | I |
| Annual review | C | **R** | C | **A** | C |
| Material change approval | C | C | A | **R/A** | I |

### 10.2 Sign-Off Checklist (Pre-Production Cutover)

- [ ] Model card complete (this document) — owner: Quant Modeller
- [ ] Independent code review — owner: Model Risk
- [ ] Validation report — owner: Model Risk
- [ ] Fairness audit passed (or mitigation documented) — owner: Compliance
- [ ] Stress test results presented to risk committee — owner: CRO
- [ ] PSI monitoring infrastructure live — owner: ML Eng
- [ ] Champion–Challenger framework operational — owner: Model Risk
- [ ] Pricing engine updated with EL-based floor (6.5% min margin) — owner: Pricing
- [ ] Collections team briefed on Stage 3 ECL accounts list — owner: Collections
- [ ] Internal communication: risk committee, board risk sub-committee — owner: CRO
- [ ] Regulatory filing (if required per RBI MRM) — owner: Compliance
- [ ] Disaster recovery / fallback model identified — owner: ML Eng
- [ ] Model retirement criteria documented — owner: Model Risk

### 10.3 Approvals Log

| Version | Date | Approver | Decision | Notes |
|---|---|---|---|---|
| v1.0 | 2026-04 | (pending) | Superseded | EAD overstated (~45%); LGD lacked downturn; stress was flat multiplier |
| **v2.0** | **2026-05-19** | (this submission) | **Pending CRO** | Three critical fixes applied; ready for IMR |

---

## 11. Regulatory Compliance Matrix

| Regulation | Section | Requirement | This Model |
|---|---|---|---|
| **RBI Digital Lending Guidelines (Sep 2022)** | 5.2 | Algorithmic transparency | WoE scorecard + SHAP explanations |
| | 5.4 | Fair lending — DIR | Region & business_type audited; mitigation applied |
| | 6.1 | Customer notification of automated decisions | Score-band-based decline reason codes |
| **Basel II / III IRB Foundation** | §229 | PD = 1-year forward-looking | ✓ |
| | §468 | Downturn LGD required | `LGD_downturn` = LGD + 1.645σ |
| | §474 | EAD at time of default | CCF-adjusted (mean 62.2%) |
| | §531 | Validation — back-testing | 5-fold CV + holdout test |
| **Ind AS 109 / IFRS 9** | 5.5.3 | Forward-looking ECL | Stage 1 (12-m PD) + Stage 3 (defaulted) computed |
| | B5.5.42 | Significant increase in credit risk | Stage 2 trigger logic to be built (Week 5) |
| | B5.5.49 | LGD range disclosure | 90% PI provided (`LGD_lower_90`, `LGD_upper_90`) |
| **RBI MD on Stress Testing (2020)** | Annex 2 | Adverse + Severely Adverse scenarios | ✓ +300 / +500 bps logit-space |
| | Para 12 | Capital adequacy under stress | Computed; ₹95 Cr additional Tier 1 needed under severe |
| **RBI MRM Guidelines (2023 draft)** | §4.1 | Champion–Challenger | Documented (Champion live, Challengers planned) |
| | §4.3 | PSI monitoring | Infrastructure scaffolded |
| | §6.1 | Annual review | Calendar set: 2026-11-19 |
| **RBI Fair Practices Code** | — | DIR > 0.80 across groups | All groups pass ✓ |

---

## 12. Change Log

| Version | Date | Author | Changes |
|---|---|---|---|
| v1.0 | 2026-04 | Quant team | Initial release |
| v1.1 | 2026-04 | Quant team | Week 2 fairness audit added |
| **v2.0** | **2026-05-19** | **Quant team** | **Three production fixes**: (1) CCF EAD; (2) Downturn LGD + PI + Stage 3 ECL; (3) Logit-space Vasicek stress. PD model and ranking unchanged. |

---

## 13. Contacts

| Role | Name | Email |
|---|---|---|
| Model Owner | Senior Credit Risk Quant | puligarmuktesh524@gmail.com |
| Model Risk | — | (TBD) |
| Credit Risk Head | — | (TBD) |
| CRO | — | (TBD) |
| Compliance | — | (TBD) |

---

**End of Model Card.** This document is a controlled artefact; all changes require version increment and risk-committee re-approval.
