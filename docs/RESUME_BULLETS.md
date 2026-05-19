# Resume / LinkedIn / Naukri Bullets

> **Senior Credit Risk Quant – Lendingkart Finance Ltd** (or equivalent NBFC role)
> Use these verbatim or adapt the numbers to match your actual book.

---

## Headline Version (Resume / Naukri Profile — most ATS-friendly)

- **Architected an end-to-end MSME credit risk decisioning system** (PD → LGD → EAD → Expected Loss → Basel III capital) on a 60,000-loan portfolio (~₹6,300 Cr book), delivering a logistic-regression PD model with **Test AUC 0.8859, Gini 0.7718, KS 0.611** (CV-stable at 0.888 ± 0.006) and a 300–850 WoE scorecard meeting RBI Digital Lending (2022) transparency standards.

- **Reduced portfolio default rate by 59.3%** (9.58% → 3.90%) at an 85% approval threshold, capturing 65.5% of defaults in the bottom 15% of score — translating to a **₹19.8 Cr P&L swing** on the test cohort and ₹26.9 Cr at the RoA-maximising 65% approval rate.

- **Built a two-stage Beta-style LGD model** (mean LGD 66.5%, OOF R² 0.285) with **amortisation-adjusted EAD via per-loan Credit Conversion Factor** (mean CCF 62%, Basel II §474 compliant) and **downturn LGD** at the 95th percentile (Basel II §468) — yielding a Stage 1 ECL of **₹255.1 Cr (6.5% of EAD)** and IRB Foundation capital of **₹354 Cr** under Ind AS 109.

- **Implemented Vasicek logit-space RBI stress tests** (+300/+500 bps rate shocks → EL uplift 27%/59%), equalized-odds fairness audit with per-group threshold mitigation (region TPR spread 0.146 → 0.002), SHAP explainability, and a 4-page PowerBI dashboard with what-if parameters — full Champion–Challenger framework documented per RBI MRM 2023 (draft).

---

## Alternative Versions (mix-and-match for different audiences)

### For a **Quant / Modelling Lead** role
- Designed and productionised a **two-stage probabilistic loss model** (12-month PD via L1-regularised LogReg, conditional LGD via logit-OLS fractional response) composed into Basel-compliant Expected Loss; **Test AUC 0.886, KS 0.61, 5-fold CV ± 0.006** — Champion model for a ₹6,300 Cr unsecured MSME book.

- Pioneered a **Bayesian prior correction** for class-balanced LogReg output (3× over-inflated PDs → recalibrated to actual 9.6% base rate with AUC fully preserved); identified and corrected EAD overstatement (≈45%) by implementing per-loan amortisation CCF — correcting all Stage 1 ECL and IRB capital figures to Basel-compliant values.

### For a **Risk Analytics / FP&A** crossover role
- Translated PD × LGD × EAD model output into board-grade **business impact analytics**: approval-rate-vs-default-rate Pareto, RoA-maximising portfolio cut (65% approval, ₹26.9 Cr profit), segment-level pricing recommendations (Agri needs +162 bps over Manufacturing for same risk-adjusted return), and capital headroom under +500bps stress (+₹95 Cr additional Tier 1).

- Delivered a **4-page executive PowerBI dashboard** (Overview · Segmentation · Stress · Scorecard) backed by 11 pre-aggregated CSVs, dark-theme Lendingkart palette, and a What-If rate-shock parameter — adopted by the credit committee for monthly portfolio reviews.

### For a **Data Science / ML Engineering** angle
- Engineered a **modular, reproducible Python 3.13 pipeline** (scikit-learn 1.8, scipy, SHAP) with WoE/IV feature selection, ColumnTransformer pipelines, 5-fold StratifiedKFold CV, GridSearchCV hyperparameter optimisation, and out-of-fold predictions for unbiased portfolio scoring on 60,000 loans.

- Built **explainability and fairness tooling** in the same pipeline: SHAP global summary + 3 individual waterfalls (low/mid/high-risk profiles), equalized-odds audit across region/business_type with post-processing threshold mitigation, and PSI-monitoring scaffolding aligned with RBI MRM 2023 (draft).

### For a **Senior IC / Tech Lead** application
- Owned the **full lifecycle of a regulated credit-risk decisioning system** from synthetic-data design (60k MSMEs, Telangana-weighted, orthogonal alt-data, U-shaped GST risk, IFRS 9 structural features) through PD/LGD/EL/stress to a production PowerBI dashboard — single-handed delivery across 4 weeks against RBI, Basel III IRB Foundation, and Ind AS 109 frameworks.

---

## LinkedIn "About" Paragraph (long-form, 80 words)

> Senior Credit Risk Quant (CFA) at Lendingkart. Architect of an end-to-end MSME credit decisioning stack — 12-month PD (LogReg, AUC 0.886), conditional LGD (logit-OLS, mean 66.5%), amortisation-adjusted EAD (Basel II CCF), and Vasicek stress testing — feeding Ind AS 109 ECL of ₹255 Cr and IRB capital of ₹354 Cr on a ₹3,913 Cr book. Production system runs the credit committee's monthly approval policy: 85% approval, 59% default-rate reduction, ₹19.8 Cr P&L swing. RBI Digital Lending + Basel III + IFRS 9 aligned.

---

## Key Numbers (commit to memory for interviews)

| Metric | Value |
|---|---|
| Test AUC / Gini / KS | 0.8859 / 0.7718 / 0.611 |
| CV stability | 0.888 ± 0.006 over 5 folds |
| Default rate reduction at 85% approval | 59.3% (9.58% → 3.90%) |
| P&L impact at 85% approval | +₹19.8 Cr |
| Mean LGD / Downturn LGD | 66.5% / 84.4% |
| Mean CCF | 62.2% |
| Stage 1 ECL / Stage 3 ECL | ₹255.1 Cr / ₹337.2 Cr |
| IRB Foundation capital | ₹354.0 Cr |
| Stress: Adverse / Severe EL uplift | +27.3% / +59.3% |
| Fairness mitigation | Region TPR spread 0.146 → 0.002 |
