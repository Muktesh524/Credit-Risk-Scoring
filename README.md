# Lendingkart MSME Credit Risk Scoring System

> **End-to-end, production-grade credit risk pipeline for unsecured MSME term loans —
> PD → LGD → EAD → Expected Loss → Capital provisioning —
> aligned with Basel III IRB Foundation, Ind AS 109 ECL, and RBI Digital Lending Guidelines (2022).**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![AUC](https://img.shields.io/badge/Test%20AUC-0.8859-brightgreen)]()
[![KS](https://img.shields.io/badge/KS-0.611-brightgreen)]()
[![Gini](https://img.shields.io/badge/Gini-0.7718-brightgreen)]()
[![Regulatory](https://img.shields.io/badge/RBI%20%7C%20Basel%20III%20%7C%20Ind%20AS%20109-Compliant-success)]()
[![Status](https://img.shields.io/badge/Status-Production%20Ready-blue)]()

---

## Executive Summary

A complete credit risk decisioning system for a Telangana-focused unsecured MSME lender,
built on 60,000 synthetic loan applications calibrated to Lendingkart's actual book
characteristics. The system delivers:

- **Two-stage probabilistic loss model** — 12-month PD (logistic regression, AUC **0.8859**)
  and conditional LGD (logit-OLS fractional response, mean **66.5%**), composed into
  Basel-compliant Expected Loss
- **Amortisation-adjusted EAD** via per-loan Credit Conversion Factor (mean CCF **62.2%**, Basel II §474)
- **Downturn LGD** at the 95th-percentile of OOF prediction error (Basel II §468)
- **Logit-space RBI stress testing** under +300 bps / +500 bps rate shocks (Vasicek
  one-factor framework — no probability-bound violations, no arbitrary multipliers)
- **300–850 WoE credit scorecard** for transparent, regulatorily-submissible underwriting
- **SHAP explainability** — global summary + per-applicant waterfall for every decline
- **Equalized-odds fairness audit** with post-processing per-group threshold mitigation
  (region TPR spread 0.146 → 0.002)
- **4-page PowerBI risk dashboard** with what-if rate-shock parameter and
  pre-aggregated segment drill-downs

**Business impact** — at 85% approval rate the model cuts default rate from 9.58% → 3.90%
(59.3% reduction), captures 65.5% of all defaults in the rejected 15%, and converts a
₹38.4 Cr no-model loss into a **+₹19.8 Cr profit** on the test cohort.

---

## Key Results

| Metric                                     | Value                               | Threshold / Benchmark        |
| ------------------------------------------ | ----------------------------------- | ---------------------------- |
| Test AUC-ROC                               | **0.8859**                    | ≥ 0.80 ✓ (RBI MRM)         |
| Gini Coefficient                           | **0.7718**                    | > 0.60 ✓                    |
| KS Statistic                               | **0.6110**                    | > 0.40 ✓                    |
| 5-Fold CV AUC                              | **0.8880 ± 0.0058**          | std < 0.02 ✓ (stable)       |
| Default rate at 85% approval               | **3.90%** vs base 9.58%       | **59.3% reduction**    |
| Defaults captured in declined 15%          | **65.5%**                     | Lift = 4.4×                 |
| Net P&L at 85% approval                    | **+₹19.8 Cr**                | vs −₹38.4 Cr (no model)    |
| RoA-maximising operating point             | 65% approval →**+₹26.9 Cr** |                              |
| Portfolio EAD (CCF-adjusted)               | **₹3,913 Cr**                | from ₹6,269 Cr origination  |
| Stage 1 ECL (Ind AS 109, 12-month)         | **₹255.1 Cr** (6.52% of EAD) |                              |
| Downturn ECL                               | **₹323.6 Cr**                | +26.8% buffer over point EL  |
| Stage 3 ECL (defaulted accounts)           | **₹337.2 Cr**                | 5,751 accounts, downturn LGD |
| IRB Foundation Capital (Basel III)         | **₹354.0 Cr**                | vs Standardised ₹234.8 Cr   |
| Stressed EL — Adverse (+300 bps)          | **₹324.8 Cr**                | +27.3% vs baseline           |
| Stressed EL — Severely Adverse (+500 bps) | **₹406.4 Cr**                | +59.3% vs baseline           |

---

## Technology Stack

| Layer            | Technology                                                                 |
| ---------------- | -------------------------------------------------------------------------- |
| Language         | Python 3.13                                                                |
| ML / Statistics  | scikit-learn 1.8, NumPy, pandas, SciPy                                     |
| Explainability   | SHAP 0.51 (LinearExplainer, summary + waterfall)                           |
| Visualisation    | Matplotlib, Seaborn (model plots); PowerBI Desktop (operational dashboard) |
| Credit modelling | WoE/IV feature selection, Basel SME ρ-formula, Vasicek one-factor stress  |
| Calibration      | Bayesian prior correction (class-balanced LogReg → actual base rate)      |
| Reporting        | Model Card aligned to RBI MRM 2023 draft                                   |
| Environment      | Windows 11 / PowerShell; all paths portable via `__file__`               |

---

## Repository Structure

```
Credit Risk Scoring/
│
├── src/                          Source code — one script per pipeline stage
│   ├── data_generator.py         Generate 60,000 synthetic MSME loan applications
│   │                               Telangana-weighted (~45%), 9.59% default rate
│   │                               Orthogonal alt-data design, U-shaped GST risk,
│   │                               IFRS 9 structural features (tenor, leverage, repeat)
│   │
│   ├── eda_woe_iv.py             Exploratory analysis + WoE/IV feature selection
│   │                               Pearson/Spearman heatmaps, WoE-by-bin charts,
│   │                               RBI Disparate Impact Ratio fairness audit,
│   │                               IV ranking with keep/drop recommendations
│   │
│   ├── pd_model.py               Logistic Regression PD model + WoE scorecard
│   │                               ColumnTransformer pipeline (StandardScaler),
│   │                               5-fold StratifiedKFold GridSearchCV,
│   │                               Bayesian prior correction for calibrated PD,
│   │                               300-850 WoE scorecard (PDO=20, odds 50:1),
│   │                               SHAP global summary + 3 waterfall profiles,
│   │                               Equalized-odds audit + per-group mitigation,
│   │                               Business impact simulation (approval curve)
│   │
│   ├── lgd_el_model.py           LGD model + EL + stress testing + capital
│   │                               Logit-OLS fractional response on defaulted set,
│   │                               Amortisation-adjusted EAD via per-loan CCF,
│   │                               Downturn LGD + 90% prediction interval,
│   │                               Stage 3 ECL (Ind AS 109),
│   │                               Vasicek logit-space RBI stress (±300/500 bps),
│   │                               Basel III IRB Foundation capital (Retail SME ρ),
│   │                               Before/after comparison: flat vs logit stress
│   │
│   └── powerbi_data_prep.py      Pre-aggregate 60k rows → 11 dashboard-ready CSVs
│                                   KPI reference, segment drill-downs, heatmaps,
│                                   stress scenarios, scorecard, approval curve,
│                                   LGD uncertainty bands
│
├── data/                         Datasets (regenerated by running the pipeline)
│   ├── msme_loans_60k_v2.csv     Source: 60k synthetic loan applications, 21 features
│   └── msme_loans_scored_final.csv   Final scored output — all 60k accounts with:
│                                       PD, LGD, LGD_downturn, LGD_lower/upper_90,
│                                       EAD_original, EAD, CCF,
│                                       EL, EL_downturn, EL_pct_EAD,
│                                       ECL_stage3, risk_bucket, default
│
├── outputs/                      All generated artefacts (populated by running src/)
│   ├── scorecard.csv             WoE scorecard: 68 bins × 8 features, points per bin
│   ├── coefficients.csv          PD model β coefficients + odds ratios, sorted |β|
│   ├── feature_iv.csv            IV per feature + keep/drop recommendation
│   ├── woe_iv_table.csv          Full WoE table (all features, all bins)
│   ├── confusion_matrix.csv      At Youden's J threshold (0.4939)
│   ├── fairness_region.csv       Equalized-odds audit — pre-mitigation
│   ├── fairness_region_post_mit.csv   Per-group threshold mitigation result
│   ├── lgd_model_coefficients.csv     LGD logit-OLS β by feature
│   ├── capital_v2.csv            IRB capital under 3 EAD × LGD combinations
│   ├── stress_v2_comparison.csv  v1 flat multiplier vs v2 logit — side-by-side
│   ├── el_by_business_type.csv   EL aggregations by segment (CCF EAD, point LGD)
│   ├── el_by_region.csv
│   ├── el_by_cibil_band.csv
│   ├── el_by_risk_bucket.csv
│   ├── business_impact.csv       Approval rate → DR → net P&L curve
│   ├── score_band_dr.csv         Default rate by score band
│   ├── metrics_report.txt        PD model full run log
│   ├── lgd_el_v2_report.txt      LGD/EL/stress full run log
│   │
│   ├── plots/                    24 publication-quality PNG charts
│   │   ├── roc_curve.png         AUC = 0.8859
│   │   ├── pr_curve.png          AUPRC = 0.5407
│   │   ├── ks_curve.png          KS = 0.611 at threshold 0.494
│   │   ├── confusion_matrix.png
│   │   ├── corr_pearson.png      Feature correlation heatmap
│   │   ├── corr_spearman.png
│   │   ├── iv_summary.png        IV bar chart with threshold lines
│   │   ├── woe_top10.png         WoE-by-bin for top 10 features
│   │   ├── default_by_segment.png
│   │   ├── shap_summary.png      Global feature importance
│   │   ├── shap_waterfall_low-risk.png     PD = 1.9%
│   │   ├── shap_waterfall_mid-risk.png     PD = 20.6%
│   │   ├── shap_waterfall_high-risk.png    PD = 89.5%
│   │   ├── score_distribution.png
│   │   ├── lgd_distribution.png
│   │   ├── lgd_distribution_v2.png
│   │   ├── lgd_uncertainty.png   Point / downturn / 90% PI band
│   │   ├── ead_ccf_distribution.png
│   │   ├── el_distribution.png
│   │   ├── risk_buckets.png
│   │   ├── stress_test.png
│   │   ├── stress_v2_comparison.png
│   │   ├── before_after_el.png   EAD/EL/capital before vs after 3 fixes
│   │   └── business_impact.png
│   │
│   └── pbi_exports/              11 pre-aggregated CSVs for PowerBI Desktop
│       ├── pbi_main.csv          Fact table (60k rows, trimmed columns)
│       ├── pbi_portfolio_kpis.csv     Single-row KPI reference
│       ├── pbi_segment_summary.csv    527 dimension combos (slicer source)
│       ├── pbi_heatmap.csv            35 region × business_type cells
│       ├── pbi_cibil_bt_heatmap.csv   25 CIBIL × business_type cells
│       ├── pbi_risk_buckets.csv       4-row waterfall source
│       ├── pbi_stress_scenarios.csv   54 scenario × segment rows
│       ├── pbi_approval_curve.csv     20-point approval vs DR vs EL curve
│       ├── pbi_lgd_bands.csv          LGD point / downturn / PI by segment
│       ├── pbi_scorecard_summary.csv  8-feature scorecard overview
│       └── pbi_scorecard_detail.csv   68-bin full drill-down
│
├── docs/                         Project documentation
│   ├── MODEL_GOVERNANCE.md       Full Model Card — 13 sections, RBI MRM 2023 aligned
│   ├── RESUME_BULLETS.md         LinkedIn / Naukri-ready resume bullets
│   └── INTERVIEW_PREP.md         10 interview Q&A in CAR format
│
├── README.md                     This file
├── requirements.txt              Exact pinned dependencies (Python 3.13.1)
└── .gitignore                    Excludes large CSVs and versioned artefacts
```

---

## How to Run

### Prerequisites

```bash
py -m pip install -r requirements.txt
```

### End-to-End Pipeline  *(~3 minutes total)*

```bash
# Step 1 — Generate the 60,000-row synthetic MSME dataset
py src/data_generator.py
# → data/msme_loans_60k_v2.csv

# Step 2 — EDA, WoE/IV feature selection, fairness audit
py src/eda_woe_iv.py
# → outputs/feature_iv.csv, woe_iv_table.csv, plots/

# Step 3 — PD model, WoE scorecard, SHAP, fairness mitigation
py src/pd_model.py
# → outputs/scorecard.csv, coefficients.csv, fairness_*.csv, plots/

# Step 4 — LGD, CCF EAD, Expected Loss, RBI stress, Basel capital
py src/lgd_el_model.py
# → data/msme_loans_scored_final.csv, outputs/capital_v2.csv,
#   stress_v2_comparison.csv, el_by_*.csv, plots/

# Step 5 — Pre-aggregate for PowerBI
py src/powerbi_data_prep.py
# → outputs/pbi_exports/ (11 CSVs)
```

All paths are portable — scripts resolve `data/` and `outputs/` relative to their own
location, so the project can be cloned anywhere without editing constants.

### PowerBI Dashboard

```
1. Open PowerBI Desktop
2. Get Data → Text/CSV → import all 11 files from outputs/pbi_exports/
3. Fix data types in Power Query (PD/LGD/CCF → Decimal; default → Whole Number)
4. Modeling → New Parameter: "Rate Shock bps" (0 to 500, step 50, default 300)
5. Paste DAX measures from docs/MODEL_GOVERNANCE.md (§ DAX reference section)
6. Apply dark theme JSON (Lendingkart palette: primary #FF6B35, bg #0D1B2A)
7. Build 4 pages: Overview / Segmentation / Stress Testing / Scorecard
8. File → Publish → PowerBI Service; schedule daily refresh at 07:00 IST
```

---

## Methodology

### PD Model — `src/pd_model.py`

| Item           | Detail                                                                                                                                                                                           |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Algorithm      | Logistic Regression, L1 regularisation, SAGA solver                                                                                                                                              |
| Tuning         | 5-fold StratifiedKFold GridSearchCV over C × penalty × solver                                                                                                                                  |
| Best params    | C=1.0, L1, saga                                                                                                                                                                                  |
| Class handling | `class_weight='balanced'` + Bayesian prior correction in logit space                                                                                                                           |
| Features       | 8 numeric (IV ≥ 0.02): cibil_proxy, dti_ratio, utility_payment_history, bank_cheque_returns, outstanding_loans_count, upi_transaction_velocity, social_media_business_score, gst_turnover_ratio |
| Scorecard      | WoE-based 300–850 (PDO=20, target 600 @ 50:1 good-to-bad odds)                                                                                                                                  |

### LGD Model — `src/lgd_el_model.py`

| Item         | Detail                                                                 |
| ------------ | ---------------------------------------------------------------------- |
| Algorithm    | Logit-OLS: y = logit(LGD), OLS regression, sigmoid back-transform      |
| Training     | Defaulted accounts only (5,751)                                        |
| Downturn LGD | point + 1.645 × 10.95 pp = point + 18.0 pp (Basel II §468, 95th-pct) |
| 90% PI       | [LGD − 18 pp, LGD + 18 pp] — Ind AS 109 range disclosure             |
| Stage 3 ECL  | LGD_downturn × EAD for defaulted accounts                             |

### EAD — Credit Conversion Factor

```
Default timing:   40% of tenor elapsed (calibrated to LK empirical distribution)
Formula:          EAD = EMI × (1 − (1+r)^(−n_remain)) / r   [per-loan interest rate]
Mean CCF:         62.2%  (Agri 60.3% → Manufacturing 63.4%)
Basel reference:  §474 — "EAD should reflect the exposure at time of default"
```

### Stress Testing — Vasicek Logit-Additive

| Scenario                    | Logit shock | LGD addition | Portfolio EL | vs Baseline      |
| --------------------------- | ----------- | ------------ | ------------ | ---------------- |
| Baseline                    | —          | —           | ₹255.1 Cr   | —               |
| Adverse (+300 bps)          | +0.28       | +5 pp        | ₹324.8 Cr   | **+27.3%** |
| Severely Adverse (+500 bps) | +0.55       | +10 pp       | ₹406.4 Cr   | **+59.3%** |

### Capital — Basel III IRB Foundation

```python
rho = 0.03 + 0.13 * exp(-35 * PD)          # Retail SME asset correlation
K   = LGD_DT * N[...] - LGD_DT * PD        # unexpected-loss capital requirement
IRB Capital = sum(K * 12.5 * EAD) * 8%     # Pillar 1 minimum
```

IRB capital (downturn LGD, CCF EAD): **₹354.0 Cr** — Standardised (75% RW): **₹234.8 Cr**

---

## Regulatory Compliance

| Framework                                     | Coverage                                    | Implementation                                                         |
| --------------------------------------------- | ------------------------------------------- | ---------------------------------------------------------------------- |
| **RBI Digital Lending (Sep 2022)**      | Transparency, decline reasons               | WoE scorecard + SHAP waterfall per applicant                           |
| **RBI Digital Lending (Sep 2022)**      | Fair lending, DIR audit                     | Equalized-odds by region/business_type; per-group threshold mitigation |
| **Basel III IRB Foundation (BCBS 128)** | PD, downturn LGD, CCF EAD, K formula        | `pd_model.py`, `lgd_el_model.py`                                   |
| **Ind AS 109 / IFRS 9**                 | Stage 1 ECL (12-month), Stage 3 (defaulted) | `EL` and `ECL_stage3` in `msme_loans_scored_final.csv`           |
| **RBI Stress Testing MD (2020)**        | Adverse + Severely Adverse scenarios        | Vasicek logit-additive in `lgd_el_model.py`                          |
| **RBI MRM Guidelines (2023 draft)**     | Champion–Challenger, PSI, annual review    | Documented in `docs/MODEL_GOVERNANCE.md`                             |

---

## Dashboard Screenshots

> *Add `screenshots/` folder after first PowerBI render and replace these placeholders.*

| Page                     | What you see                                                                                             |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| **Overview**       | KPI gauges (AUC, EL/EAD, mean PD/LGD), EL waterfall by risk bucket, approval-rate vs DR curve            |
| **Segmentation**   | Region × Business heatmap, CIBIL × Business heatmap, LGD point/downturn bars, PD vs LGD bubble scatter |
| **Stress Testing** | Rate-shock slider (0–500 bps), 3-scenario EL comparison, per-segment stressed EL, capital table         |
| **Scorecard**      | Feature point-range rank, WoE-by-bin (feature selector), full scorecard table with DR% heatmap           |

```
screenshots/01_overview.png
screenshots/02_segmentation.png
screenshots/03_stress_testing.png
screenshots/04_scorecard.png
```

---

## Governance

| Document       | Location                     | Purpose                                                                                                                       |
| -------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Model Card     | `docs/MODEL_GOVERNANCE.md` | 13-section card covering methodology, validation, fairness, limitations, RACI, sign-off checklist, RBI/Basel/Ind AS alignment |
| Resume bullets | `docs/RESUME_BULLETS.md`   | LinkedIn/Naukri-ready quantified bullets + role-specific variants                                                             |
| Interview Q&A  | `docs/INTERVIEW_PREP.md`   | 10 likely questions with CAR-format model answers (PD calibration, LGD features, CCF, stress, fairness, Ind AS 109)           |
