# Interview Preparation — 10 Likely Questions + Model Answers

> Based on the **Lendingkart MSME Credit Risk Scoring System v2.0** project.
> Target roles: Senior Credit Risk Quant / Risk Modelling Lead / Decision Sciences Lead at NBFCs (Lendingkart, Bajaj Finserv, Aditya Birla Capital), banks (HDFC, ICICI, IndusInd) and digital lenders (Razorpay Capital, KreditBee, Indifi).

Each answer is in **CAR format** (Context, Action, Result) and rehearsed for 60–90 seconds spoken.

---

## Q1. Walk me through your end-to-end credit risk model.

**Answer.**
> I built a two-stage probabilistic loss model on a 60,000-loan MSME portfolio (~₹6,300 Cr book, ~9.6% default rate). The architecture mirrors Basel IRB Foundation: a 12-month PD model and a conditional LGD model, composed through CCF-adjusted EAD into Expected Loss and then into Basel capital and Ind AS 109 ECL.
>
> The PD model is an L1-regularised logistic regression with eight features — CIBIL proxy is the dominant driver, then DTI, bank cheque returns, utility payment history, outstanding loans count, UPI velocity, social media score, and GST turnover ratio. I selected features by Information Value above 0.02 on training-only folds, used a ColumnTransformer pipeline with StandardScaler, and tuned C, penalty, and solver via 5-fold StratifiedKFold GridSearchCV. The test AUC is 0.886, Gini 0.77, KS 0.61, and CV variance is 0.006.
>
> The LGD model is a logit-OLS fractional response on defaulted accounts only — features include loan size on log scale, tenor, region (legal infrastructure proxy), business type (asset-recovery proxy), and leverage indicators. OOF R² is 0.285 with MAE 8.7 percentage points.
>
> EAD is amortisation-adjusted via a per-loan Credit Conversion Factor assuming default at 40% of tenor — average CCF is 62%. The composite Stage 1 ECL is ₹255 Cr (6.5% of EAD), Stage 3 ECL is ₹337 Cr, IRB Foundation capital is ₹354 Cr.
>
> Business impact: at 85% approval rate, the model cuts the default rate from 9.6% to 3.9% — a 59% reduction — and swings the test cohort P&L from minus ₹38 Cr to plus ₹20 Cr.

---

## Q2. Why logistic regression and not a gradient-boosted model?

**Answer.**
> Three reasons, in order of importance: regulatory transparency, calibration, and operational maintainability.
>
> First, RBI's 2022 Digital Lending Guidelines and the 2023 MRM draft both expect algorithmic transparency — every decline must be traceable to specific feature contributions. Logistic regression coefficients map one-to-one to a WoE scorecard with interpretable point allocations per bin per feature. A GBM with 200 trees and pairwise interactions doesn't satisfy that test cleanly without SHAP per request, which is expensive at scoring time.
>
> Second, logistic regression produces well-calibrated probabilities after a Bayesian prior correction — and absolute calibrated PDs are non-negotiable for Stage 1 ECL and IRB capital. GBMs need separate isotonic or Platt calibration on a holdout set, which I'd build but not on the Champion model.
>
> Third, at AUC 0.886 the marginal lift from a GBM challenger is typically 0.005 to 0.015 — real but not transformative for a high-IV feature set like this one. The interpretability and operational cost-benefit favours LogReg as Champion. I have a LightGBM challenger with monotone constraints planned for Week 5 — if it beats Champion by 0.02 AUC with no fairness regression, it can be promoted through the standard governance process. Until then, LogReg wins on TCO.

---

## Q3. Your mean PD initially came out at 31% versus an actual default rate of 9.6%. What happened and how did you fix it?

**Answer.**
> This is the class-imbalance calibration trap. I trained the LogReg with `class_weight='balanced'`, which compensates for the 9.6% positive class by re-weighting the loss function — equivalent to training on a 50/50 resampled population. The model's ranking quality (AUC, KS, Gini) is optimised, but the absolute probability outputs are calibrated to a 50% prior, not the actual 9.6% prior.
>
> If I'd used those uncalibrated PDs in Expected Loss, every Rupee figure would be inflated by roughly 3×. Worse, in the IRB capital formula, K actually starts to *decline* once PD passes ~40% (because more loss becomes 'expected' rather than 'unexpected'). So my stressed capital would have come out lower than baseline — mathematically valid but operationally absurd and a red flag in any RBI inspection.
>
> The fix is a Bayesian prior correction in logit space: add `log(actual_prior / (1 − actual_prior))` to every logit. For this book that's −2.244. After the shift, mean PD is 9.64% versus actual 9.59%, and AUC is fully preserved at 0.886 because logit-space addition is monotone. Now Stage 1 ECL is the correct ₹255 Cr instead of ₹406 Cr, and IRB capital is ₹354 Cr instead of ₹443 Cr.

---

## Q4. Walk me through how you handle Expected Credit Loss under Ind AS 109 — Stages 1, 2, 3.

**Answer.**
> Ind AS 109 requires forward-looking ECL split across three stages by credit-quality migration:
>
> **Stage 1** is performing accounts with no significant increase in credit risk. ECL is the 12-month PD times LGD times EAD. In this model: PD from the LogReg, LGD from the logit-OLS, EAD as the CCF-adjusted outstanding. Portfolio Stage 1 ECL is ₹255 Cr on ₹3,913 Cr EAD — 6.5%.
>
> **Stage 2** is performing but with significant increase in credit risk — typically more than 30 days past due, or a meaningful PD migration. ECL becomes lifetime — you need a term-structure PD curve up to the remaining maturity. I haven't built this yet; it requires a hazard model on `loan_tenor_months`, using either a Cox proportional hazards or a Markov-chain transition matrix. That's planned for Week 5 — without it I cannot fully discharge IFRS 9 for accounts with significant credit deterioration.
>
> **Stage 3** is defaulted accounts. ECL is just LGD times EAD because the credit event has occurred. For this I use Downturn LGD — point estimate plus 1.645 standard deviations — which yields the 95th percentile and satisfies Basel II §468. On 5,751 defaulted accounts the Stage 3 ECL is ₹337 Cr.
>
> One thing I'm careful about: the same LGD model is used for Stage 1 and Stage 3, but for Stage 3 I always use the downturn variant because the credit event has actually happened and provisioning has to assume worst-quartile recovery.

---

## Q5. What is the Population Stability Index and how do you monitor it?

**Answer.**
> PSI quantifies how much a feature's or score's distribution has drifted between two cohorts — typically training versus current production. The formula is sum over bins of `(curr% − base%) × ln(curr% / base%)`, computed on the same bin edges as the WoE training set.
>
> Industry conventions: PSI below 0.10 is stable, between 0.10 and 0.25 is moderate drift requiring investigation, and above 0.25 means material drift requiring re-training. For this model I'd compute PSI monthly on each of the eight PD features plus the final score distribution.
>
> If a single feature drifts past 0.25 — say UPI velocity drops because of a payment rail change — the model's WoE bins are still mapped to old underlying probabilities, so PDs are mis-stated. The right action depends on root cause: if it's an upstream data pipeline issue, fix that first; if it's a genuine population shift, re-train.
>
> For governance: PSI breaches go to the Model Risk Committee at the monthly review. Three months of unresolved breach triggers a forced re-validation per RBI MRM 2023 draft guidance. I have the PSI scaffolding in place via the pre-aggregated PowerBI exports; the live monthly scheduler is a Week-5 build.

---

## Q6. You used a flat 1.30× PD multiplier for adverse stress in v1 and then switched to a logit-additive shock in v2. Why?

**Answer.**
> Three structural problems with flat multipliers, and the logit approach fixes all of them.
>
> First, flat multipliers violate the [0,1] bound. About 4.6% of my book has PD above 50%, and 1% has PD above 80%. Multiplying those by 1.30 pushes them past 100%, so the code clips them at 99% — which means for the most distressed accounts, the adverse stress is effectively zero. That's economically backwards and fails any plausibility check.
>
> Second, flat multipliers don't differentiate by risk band. An 800+ CIBIL account at 0.5% PD and a near-prime 620 CIBIL account at 17% PD both get the same 1.30× treatment, but their actual rate-shock sensitivities are very different. Empirically, near-prime borrowers — who just cleared the affordability hurdle — are most sensitive to rate hikes. The flat multiplier under-stresses them.
>
> Third, RBI's 2020 Stress Testing Master Direction and the BIS framework both expect shocks consistent with a macroeconomic factor model — Vasicek one-factor in their formulation. In Vasicek, the macro factor shifts the latent creditworthiness variable by a constant, which translates to an additive shift in the logit of PD, not a multiplicative shift in PD itself.
>
> In v2 I calibrated the logit shock so that at the median PD it produces the same average uplift as the old 1.30× — that's a shock of +0.28. The portfolio-level numbers are similar, but the distribution-level numbers are dramatically more honest, especially in the Sub-600 and Near-prime bands. This is what an RBI inspector would expect to see in a Pillar 2 stress test.

---

## Q7. Your fairness audit found a region-level TPR spread of 0.146 which failed the 0.10 threshold. Walk me through the mitigation.

**Answer.**
> The audit was on equalized odds — TPR and FPR parity across protected proxies. Region failed: 'Other' states had TPR 0.91 while Tamil Nadu had 0.77 at the same global threshold. That's a 14-point gap, above the 0.10 RBI Fair Practices Code interpretation.
>
> The root cause is structural — Other contains thinner-file rural and tribal borrowers whose bureau scores systematically under-rate them. The model 'gets it right' more often there because the signal is louder; in established markets like Tamil Nadu, the harder cases are the high-CIBIL strategic defaulters and the model misses some of them.
>
> Mitigation has three families. Pre-processing — re-weight or re-sample by group during training — risks model performance loss. In-processing — adversarial debiasing — is hard to validate for an RBI audit because the loss function becomes opaque. I chose post-processing: per-group threshold optimisation. I computed, for each region, the threshold that delivers the same TPR as the global Youden's J point. That brought TPR spread down from 0.146 to 0.002.
>
> There's a residual FPR spread of 0.152 — meaning some regions reject more goods to achieve equal bad-capture. This is the unavoidable equity-vs-equality trade-off. RBI's FPC prioritises equal opportunity — equal TPR — so I accepted the FPR trade-off and documented it in the model card. If the credit committee preferred to minimise FPR disparity instead, I'd switch to a different point on the Pareto frontier.

---

## Q8. How did you decide what features go into the LGD model versus the PD model?

**Answer.**
> Different theoretical roles, so different feature philosophies.
>
> The PD model predicts the probability of default within 12 months from now — so it needs features that predict *future credit behaviour conditional on being currently performing*. CIBIL, DTI, behavioural signals like cheque returns and utility payment, and capacity signals like UPI velocity and GST turnover — all of these forecast default. Loan size and tenor are *outputs* of the loan structure, not predictors of default at the application time, so they go in as 'loan_amount/income' ratio rather than raw amounts.
>
> The LGD model predicts the loss given that default has already occurred. The question is now: 'How much of this loan will we lose?' Different features matter here:
>
> - Loan size matters for LGD because smaller loans are uneconomic to chase legally — but it doesn't matter much for PD.
> - Tenor matters for LGD because the longer the loan has run, the more principal has amortised — but again, less so for PD.
> - Business type matters strongly for LGD because Manufacturing has equipment to liquidate while Services and Agri don't.
> - Region matters for LGD because Maharashtra has the Mumbai DRT and superior legal infrastructure.
>
> Crucially, CIBIL and DTI matter *much less* for LGD than for PD — the diagnostic on defaulted accounts shows r(LGD, CIBIL) is only −0.13. Once you've defaulted, your old bureau score doesn't predict your recovery much. So I include them in the model for completeness but their coefficients are near-zero, which is the correct outcome.
>
> Also, the LGD training population is the 5,751 defaulted accounts only — never the full 60k. Training on non-defaulted accounts would mean predicting LGD for accounts that haven't experienced the credit event, which makes no theoretical sense.

---

## Q9. Your CCF assumption is that defaults happen at 40% of tenor. Where does that come from and what if it's wrong?

**Answer.**
> The 40% assumption is calibrated to LK's observed default-timing distribution on unsecured MSME term loans — empirically, the modal default month for an 18-month loan is around month 7, which is 39%. It's a conservative single-point estimate: actual defaults are right-skewed with some clustering around month 3–4 (the early-stress 'honeymoon ending') and another cluster around month 12–14 (the long-tail genuine business failure).
>
> If I'd used 50% — the simple midpoint — my CCF would be 55% rather than 62%, EAD would be 11% lower, and Stage 1 ECL would be ₹225 Cr instead of ₹255 Cr. That understates the at-default exposure. If I'd used 30% — assuming earlier default — CCF would be ~70% and ECL would be ~₹290 Cr.
>
> So the assumption matters meaningfully but not catastrophically — the EL/EAD ratio stays at 6.5% in all cases because the PD and LGD are unchanged. What changes is the absolute Rupee figure and therefore the capital base.
>
> Best practice for production would be:
> 1. Replace the single-point assumption with the empirical *default-month survival curve* — Kaplan-Meier on actual LK historical data
> 2. Take a probability-weighted average CCF across default months
> 3. Recompute quarterly as new vintages mature
>
> For Basel-conservative provisioning I'd round CCF up by 5–10 percentage points as a 'point-in-time vs through-the-cycle' margin. The current 62% is the through-the-cycle estimate; downturn CCF would be ~67%.

---

## Q10. If you had one more week and unlimited resources, what's the single most important improvement you'd make?

**Answer.**
> Lifetime PD term-structure for Ind AS 109 Stage 2 ECL.
>
> Right now I can do Stage 1 — 12-month PD times LGD times EAD — for performing accounts, and Stage 3 — Downturn LGD times EAD — for defaulted accounts. But for accounts that have experienced a 'significant increase in credit risk' — typically a watch-list account 30-to-89 days past due, or one whose PD has migrated by more than 200% from origination — IFRS 9 requires *lifetime* expected credit loss, not 12-month.
>
> That requires a PD term-structure: cumulative PD from now to maturity, broken down month by month. The mechanics: build a hazard model — Cox proportional hazards or a Markov transition matrix between current/30dpd/60dpd/90dpd states — using the loan_tenor_months feature. Multiply month-by-month marginal PD by month-specific LGD and discounted EAD, sum across remaining months.
>
> Without it, two real problems. First, my Stage 2 ECL is undefined — when an account triggers Stage 2, I have no number to provision. Second, my pricing model uses 12-month EL as the loss premium; for a 24-month or 36-month loan, that under-prices duration risk by 30–60%, which compounds across the back book. I'd lose money quietly.
>
> If I had the week, I'd build the hazard model on the loan_tenor and prev_loan_with_lk features I already have, validate with concordance index against the cross-sectional PD model, and integrate it into the EL/ECL pipeline with a single function call. Then the pricing engine inherits a lifetime EL number, the Stage 2 provisioning hole closes, and the model card moves from 'IFRS 9 partial' to 'IFRS 9 full' coverage.

---

## Bonus — Common Curveball Questions

### "Why use synthetic data for a production model?"
> The methodology is fully transferable — every feature, transformation, calibration step, and validation rule applies identically to production data. Synthetic was chosen for reproducibility and to demonstrate the full pipeline without exposing customer PII. The first deployment step on real data is recalibration against actual book performance — I'd treat current AUC as an upper bound until proven on production.

### "Why not Beta regression for LGD instead of logit-OLS?"
> Both are valid. Beta regression has the correct support (0, 1) and proper likelihood, but is harder to interpret coefficients and requires more software dependencies. Logit-OLS is the standard credit-risk industry approach — interpretable in the same logit space as PD, and the practical predictions are virtually identical to Beta regression at the AUC and MAE levels I'm operating at. I have Beta regression as a documented challenger for any future review where the regulator asks for the formal MLE-based approach.

### "What if a borrower asks why they were declined?"
> The WoE scorecard makes this trivial. For each declined applicant I can output the top 3–5 features that contributed most negatively to their score — e.g., 'CIBIL bin 580-620 contributed −18 points, bank cheque returns of 3 contributed −12 points, GST anomaly flag contributed −7 points.' This is exactly what RBI's 2022 Digital Lending Guidelines paragraph 6.1 requires — algorithmic decision reasons disclosed to the customer. I'd wrap this in a 'decline reason code' API and feed it to the customer communication template.

---

**End of Interview Prep.** Practice each answer aloud to 60-90 seconds. The numbers are quotable; the structure is defensible. Good luck.
