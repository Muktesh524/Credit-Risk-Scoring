"""
Lendingkart MSME Credit Risk — Data Generator v2
=================================================
Three targeted improvements vs v1 (Week 1 review findings):

Fix 1 — Alt-Data Orthogonalisation
  Problem : utility (r_cibil=0.586) and UPI (r_cibil=0.386) were almost entirely
            CIBIL variance repackaged. IVs were inflated (0.92, 0.46) and partial
            correlations with default controlling for CIBIL were near-zero.
  Solution: Two-component design — bureau channel + independent behavioral channel.
            utility  : (cibil_z × 7) + N(0,15)  → target r_cibil ≈ 0.42
            UPI      : cashflow + (cibil/30) + N(0,14) → target r_cibil ≈ 0.22
            cheques  : softer CIBIL slope            → target r_cibil ≈ -0.44
  Result  : IVs reflect genuine incremental lift; partial correlations are non-zero.

Fix 2 — GST U-Shaped Risk + gst_anomaly_flag
  Problem : GST ratio > 1.5 had DR=2.35% (LOWER than healthy 7.84%). Round-tripping
            zone was being rewarded because GST was monotone with CIBIL.
  Solution: (a) Weaken CIBIL → GST link (coefficient 1/2500 vs 1/1500 in v1).
            (b) U-shaped log-odds penalty:
                < 0.50  : +0.55 (severe under-reporting)
                0.50–0.80: +0.10 (mild under-reporting)
                0.80–1.30: −0.35 (sweet spot — rewarded)
                1.30–1.50: +0.00 (elevated — neutral)
                > 1.50  : +0.45 (round-tripping — penalised)
            (c) Binary gst_anomaly_flag (1 when GST < 0.5 or > 1.5).
  Result  : CIBIL × GST matrix shows correct U-shape; round-tripping > healthy.

Fix 3 — IFRS 9 / Basel III Structural Features
  Problem : No loan tenor → can't compute EL = PD × LGD × EAD.
            No multi-lender leverage → DTI unvalidatable.
            No repeat-borrower flag → 4–6 Gini pts of lift missing.
  Solution: Add three features with realistic distributions and log-odds effects:
            loan_tenor_months       (6–36m, business_type-specific)
            outstanding_loans_count (Poisson(DTI×4.5), +0.15 per loan in log-odds)
            prev_loan_with_lk       (30% prevalence, −0.25 protective effect)
  Result  : IFRS 9-ready dataset; near-prime band splits into two risk classes.

Output : msme_loans_60k_v2.csv  (16 original + 4 new features + 1 flag + default)
Target : 9.5% default rate (precision-calibrated via scipy.optimize.brentq)
Seed   : 20260519
"""

import os, sys, io, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.width", 110)
pd.set_option("display.max_columns", 20)

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_V2 = os.path.join(ROOT, "data", "msme_loans_60k_v2.csv")

RNG       = np.random.default_rng(seed=20260519)
N         = 60_000
TARGET_DR = 0.095      # precision-calibrated via brentq

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — CATEGORICAL DISTRIBUTIONS  (identical to v1)
# ─────────────────────────────────────────────────────────────────────────────
BUSINESS_TYPES = ["Manufacturing", "Services", "Retail", "Agri", "Tech"]
BUSINESS_P     = [0.22,            0.26,       0.30,     0.14,   0.08]

REGIONS  = ["Telangana", "Andhra Pradesh", "Karnataka",
            "Tamil Nadu", "Maharashtra",   "Gujarat", "Other"]
REGION_P = [0.45, 0.12, 0.10, 0.09, 0.10, 0.08, 0.06]

business_type = RNG.choice(BUSINESS_TYPES, size=N, p=BUSINESS_P)
region        = RNG.choice(REGIONS,        size=N, p=REGION_P)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — DEMOGRAPHICS  (identical to v1)
# ─────────────────────────────────────────────────────────────────────────────
age = np.clip(RNG.normal(39, 8.5, N), 22, 68).round().astype(int)
emp_length_months = np.clip(
    (age - 25) * 6 + RNG.normal(0, 24, N), 3, 360
).round().astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — INCOME & LOAN STRUCTURE  (identical to v1)
# ─────────────────────────────────────────────────────────────────────────────
income_mu_by_bt = {
    "Manufacturing": 14.4, "Services": 14.1, "Retail": 13.9,
    "Agri": 13.5,          "Tech":     14.8,
}
annual_income_inr = np.clip(
    np.array([RNG.lognormal(income_mu_by_bt[bt], 0.55) for bt in business_type]),
    1.5e5, 5e7
).round(0)

loan_multiple   = np.clip(RNG.normal(0.65, 0.25, N), 0.10, 2.0)
loan_amount_inr = np.clip(annual_income_inr * loan_multiple, 50_000, 2e7).round(0)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — CIBIL PROXY  (identical to v1)
# ─────────────────────────────────────────────────────────────────────────────
raw         = RNG.beta(a=6.5, b=2.8, size=N)
cibil_proxy = (300 + raw * 600).round().astype(int)

region_cibil_adj = {
    "Telangana": +8,  "Karnataka": +12, "Maharashtra": +10, "Tamil Nadu": +6,
    "Gujarat":   +5,  "Andhra Pradesh": +2, "Other": -8,
}
cibil_proxy = np.clip(
    cibil_proxy + np.array([region_cibil_adj[r] for r in region])
                + RNG.normal(0, 4, N), 300, 900
).astype(int)

cibil_std = cibil_proxy.std()          # empirical; used in orthogonalisation maths

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — DTI RATIO  (same formula; structural CIBIL correlation retained)
# ─────────────────────────────────────────────────────────────────────────────
dti_ratio = np.clip(
    0.55 - (cibil_proxy - 600) / 1200 + RNG.normal(0, 0.08, N),
    0.05, 0.85
).round(3)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — GST TURNOVER RATIO  [FIX 2 — Part A]
# Weaker CIBIL link (slope 1/2500 vs 1/1500 in v1) + larger independent noise.
# Target r_gst_cibil ≈ 0.11  (vs 0.229 in v1).
# This decouples the GST risk from bureau quality so the U-shape is visible.
# ─────────────────────────────────────────────────────────────────────────────
gst_bureau = (cibil_proxy - 650) / 2500          # analytical r contribution ≈ 0.11
gst_indep  = RNG.normal(0, 0.30, N)
gst_turnover_ratio = np.clip(1.0 + gst_bureau + gst_indep, 0.05, 3.0).round(3)

# gst_anomaly_flag: 1 when GST falls outside the legitimate operating range
gst_anomaly_flag = ((gst_turnover_ratio < 0.50) |
                    (gst_turnover_ratio > 1.50)).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — BANK CHEQUE RETURNS  [FIX 1 — Partial]
# Softer CIBIL slope and small lambda-level noise → r_cibil ≈ −0.44 (vs −0.593 v1)
# ─────────────────────────────────────────────────────────────────────────────
cheque_lambda = np.clip(
    1.5 - (cibil_proxy - 550) / 210 + RNG.normal(0, 0.15, N),
    0.05, 5.0
)
bank_cheque_returns = RNG.poisson(lam=cheque_lambda).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — ALT-DATA: TWO-COMPONENT DESIGN  [FIX 1 — Main]
#
# Each alt-data feature = bureau_channel + independent_behavioral_channel
#
# utility_payment_history:
#   bureau channel  : cibil_z × 7    → std ≈ 7   (CIBIL mediates ~18% variance)
#   behavior channel: N(0, 15)        → std = 15  (independent payment discipline)
#   combined std    : sqrt(7²+15²) ≈ 16.6
#   r_cibil target  : 7/16.6 = 0.42  (vs 0.586 v1)
#
# upi_transaction_velocity:
#   cashflow channel: (gst−1)×12     → std ≈ 3.6 (merchant GST rhythm)
#   bureau channel  : (cibil−650)/30 → std ≈ 2.9 (weak direct bureau link)
#   behavior channel: N(0, 14)        → std = 14  (independent UPI activity)
#   combined std    : ≈ 14.7
#   r_cibil target  : ≈ 0.22         (vs 0.386 v1)
# ─────────────────────────────────────────────────────────────────────────────
cibil_z = (cibil_proxy - 650) / cibil_std        # standardized CIBIL

# (a) utility_payment_history
util_bureau   = cibil_z * 7                       # bureau channel: 7 pts per CIBIL std
util_behavior = RNG.normal(0, 15, N)              # independent behavioral signal
utility_payment_history = np.clip(60 + util_bureau + util_behavior, 0, 100).round(1)

# (b) upi_transaction_velocity
upi_cashflow  = (gst_turnover_ratio - 1.0) * 12  # GST-linked cashflow rhythm
upi_bureau    = (cibil_proxy - 650) / 30          # weak direct CIBIL link
upi_behavior  = RNG.normal(0, 14, N)              # independent merchant activity
upi_transaction_velocity = np.clip(
    20 + upi_cashflow + upi_bureau + upi_behavior, 0, 220
).round(1)

# (c) social_media_business_score — minor decorrelation from v1
social_base = 48 + (cibil_proxy - 650) / 35 + np.where(
    np.isin(business_type, ["Tech", "Retail", "Services"]), 8, -3
)
social_media_business_score = np.clip(
    social_base + RNG.normal(0, 16, N), 0, 100
).round(1)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — STRUCTURAL FEATURES  [FIX 3]
# ─────────────────────────────────────────────────────────────────────────────

# (a) Loan tenor — product-lifecycle aligned, business_type specific
tenor_mu = {
    "Manufacturing": 24,   # capex / equipment cycles
    "Services":      18,   # working capital
    "Retail":        15,   # fast inventory turnover
    "Agri":          12,   # crop / kharif/rabi season
    "Tech":          20,   # project milestone tranches
}
loan_tenor_months = np.clip(
    np.array([RNG.normal(tenor_mu[bt], 5) for bt in business_type]),
    6, 36
).round().astype(int)

# (b) Outstanding loans count — Poisson, correlated with DTI
#     Higher DTI → more leveraged → more concurrent lenders
#     log-odds: +0.15 per additional loan (odds ratio ≈ 1.16)
olc_lambda = np.clip(dti_ratio * 4.5, 0.20, 6.0)
outstanding_loans_count = RNG.poisson(lam=olc_lambda).astype(int)

# (c) Previous loan with LK — repeat borrower flag
#     30% prevalence; protective: −0.25 in log-odds (odds ratio ≈ 0.78)
prev_loan_with_lk = (RNG.uniform(size=N) < 0.30).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — INTEREST RATE  (risk-based pricing, identical to v1)
# ─────────────────────────────────────────────────────────────────────────────
risk_premium  = (750 - cibil_proxy) * 0.025
interest_rate = np.clip(
    14.0 + risk_premium + RNG.normal(0, 0.9, N), 11.0, 28.0
).round(2)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — LOG-ODDS CONSTRUCTION
# Empirical z-score standardization (two-pass) + FIX 2 U-shaped GST
# ─────────────────────────────────────────────────────────────────────────────
def zs(arr):
    """Zero-mean, unit-std standardization from empirical data."""
    return (arr - arr.mean()) / np.maximum(arr.std(), 1e-8)

z_cibil    = zs(cibil_proxy)
z_dti      = zs(dti_ratio)
z_chq      = zs(bank_cheque_returns)
z_upi      = zs(upi_transaction_velocity)
z_util     = zs(utility_payment_history)
z_social   = zs(social_media_business_score)
z_emp      = zs(emp_length_months)
lti        = loan_amount_inr / np.maximum(annual_income_inr, 1.0)
z_loan_inc = zs(lti)

# FIX 2 — U-shaped GST risk function (replaces v1's −0.45×z_gst monotone term)
def gst_log_odds(g):
    """
    Sweet spot 0.80–1.30 gets rewarded.
    Both tails (under-reporting < 0.50, round-tripping > 1.50) are penalised.
    Correctly models the non-monotone fraud/risk relationship.
    """
    return np.where(g < 0.50,  +0.55,    # severe under-reporting
           np.where(g < 0.80,  +0.10,    # mild under-reporting
           np.where(g < 1.30,  -0.35,    # sweet spot — rewarded
           np.where(g < 1.50,  +0.00,    # elevated — neutral/monitor
                               +0.45)))) # round-tripping — penalised

gst_risk = gst_log_odds(gst_turnover_ratio)

# Business-type baseline (identical to v1)
bt_lo = {"Manufacturing": -0.15, "Services": 0.00, "Retail": 0.10,
          "Agri": 0.35,          "Tech": -0.20}
bt_adj = np.array([bt_lo[bt] for bt in business_type])

# Region baseline (identical to v1)
rg_lo = {"Telangana": -0.10, "Karnataka": -0.08, "Maharashtra": -0.05,
          "Tamil Nadu": -0.03, "Gujarat": -0.04, "Andhra Pradesh": 0.02, "Other": 0.15}
rg_adj = np.array([rg_lo[r] for r in region])

# Noise draw — done ONCE here, before intercept calibration
noise = RNG.normal(0, 0.35, N)

# Feature-driven log-odds (no intercept yet)
z_feat = (
    - 0.95 * z_cibil               # bureau anchor (strongest single driver)
    + 0.55 * z_dti                 # affordability stress
    + gst_risk                     # U-shaped cashflow quality [FIX 2]
    + 0.40 * z_chq                 # cheque return distress
    - 0.25 * z_upi                 # UPI cashflow health (genuine lift now)
    - 0.30 * z_util                # utility payment discipline (genuine lift now)
    - 0.12 * z_social              # social business presence
    - 0.18 * z_emp                 # business vintage
    + 0.30 * z_loan_inc            # loan-to-income stress
    + bt_adj                       # segment baseline
    + rg_adj                       # region baseline
    + 0.15 * outstanding_loans_count  # leverage effect [FIX 3]
    - 0.25 * prev_loan_with_lk        # repeat-borrower protection [FIX 3]
    + noise                           # idiosyncratic
)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 — INTERCEPT CALIBRATION via brentq
# Finds exact intercept c such that mean(sigmoid(c + z_feat)) = TARGET_DR
# ─────────────────────────────────────────────────────────────────────────────
def excess_dr(c):
    return expit(c + z_feat).mean() - TARGET_DR

intercept_v2 = brentq(excess_dr, -8.0, 3.0, xtol=1e-10)
p_default    = expit(intercept_v2 + z_feat)
default      = (RNG.uniform(size=N) < p_default).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13 — ASSEMBLE DATAFRAME
# ─────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame({
    # ── Identifiers ──────────────────────────────
    "applicant_id":                np.arange(1, N + 1),
    # ── Demographics ─────────────────────────────
    "age":                         age,
    "emp_length_months":           emp_length_months,
    # ── Income & Loan ────────────────────────────
    "annual_income_inr":           annual_income_inr.astype(np.int64),
    "loan_amount_inr":             loan_amount_inr.astype(np.int64),
    "loan_tenor_months":           loan_tenor_months,         # NEW [Fix 3]
    "interest_rate":               interest_rate,
    # ── Bureau ───────────────────────────────────
    "cibil_proxy":                 cibil_proxy,
    "dti_ratio":                   dti_ratio,
    # ── Multi-lender & Behavioural ───────────────
    "outstanding_loans_count":     outstanding_loans_count,   # NEW [Fix 3]
    "prev_loan_with_lk":           prev_loan_with_lk,         # NEW [Fix 3]
    # ── Categorical ──────────────────────────────
    "business_type":               business_type,
    "region":                      region,
    # ── Cashflow & GST ───────────────────────────
    "gst_turnover_ratio":          gst_turnover_ratio,
    "gst_anomaly_flag":            gst_anomaly_flag,          # NEW [Fix 2]
    "bank_cheque_returns":         bank_cheque_returns,
    # ── Alt-Data ─────────────────────────────────
    "upi_transaction_velocity":    upi_transaction_velocity,
    "utility_payment_history":     utility_payment_history,
    "social_media_business_score": social_media_business_score,
    # ── Target ───────────────────────────────────
    "default":                     default,
})

# CIBIL bucket (standard LK cut-offs)
df["cibil_bucket"] = pd.cut(
    df["cibil_proxy"],
    bins=[299, 600, 680, 740, 800, 901],
    labels=["Sub-600 (Subprime)", "600-680 (Near-prime)",
            "680-740 (Prime)",    "740-800 (Super-prime)", "800+ (Elite)"]
)

df.to_csv(OUT_V2, index=False)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 14 — DIAGNOSTICS
# ─────────────────────────────────────────────────────────────────────────────
def hdr(title, w=78):
    bar = "=" * w
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)

def sub(title):
    print(f"\n  --- {title} ---")

TARGET = "default"
overall_dr = df[TARGET].mean()

hdr("LENDINGKART MSME CREDIT RISK v2 — GENERATION DIAGNOSTICS")
print(f"  Output   : {OUT_V2}")
print(f"  Rows     : {len(df):,}")
print(f"  Features : {df.shape[1] - 2}  (excl applicant_id + cibil_bucket)")
print(f"  Calibrated intercept : {intercept_v2:.6f}")
print(f"  E[default] from sigmoid (target): {p_default.mean()*100:.4f}%")
print(f"  Empirical default rate (actual)  : {overall_dr*100:.4f}%  "
      f"({default.sum():,} defaults / {N:,} accounts)")

# ── A. Default rate by CIBIL bucket ──────────────────────────────────────────
sub("DEFAULT RATE BY CIBIL BUCKET")
cibil_dr = (df.groupby("cibil_bucket", observed=True)[TARGET]
              .agg(count="count", defaults="sum", dr="mean")
              .assign(dr_pct=lambda x: (x["dr"]*100).round(2),
                      lift=lambda x: (x["dr"] / overall_dr).round(3))
              .drop(columns="dr"))
print(cibil_dr.to_string())

# ── B. Default rate by business_type ─────────────────────────────────────────
sub("DEFAULT RATE BY BUSINESS TYPE")
bt_dr = (df.groupby("business_type")[TARGET]
           .agg(count="count", defaults="sum", dr="mean")
           .assign(dr_pct=lambda x: (x["dr"]*100).round(2),
                   lift=lambda x: (x["dr"] / overall_dr).round(3))
           .drop(columns="dr")
           .sort_values("dr_pct", ascending=False))
print(bt_dr.to_string())

# ── C. Default rate by region ─────────────────────────────────────────────────
sub("DEFAULT RATE BY REGION")
rg_dr = (df.groupby("region")[TARGET]
           .agg(count="count", defaults="sum", dr="mean")
           .assign(dr_pct=lambda x: (x["dr"]*100).round(2),
                   lift=lambda x: (x["dr"] / overall_dr).round(3))
           .drop(columns="dr")
           .sort_values("dr_pct", ascending=False))
print(rg_dr.to_string())

# ── D. CIBIL x GST matrix — FIX 2 verification ───────────────────────────────
sub("CIBIL x GST ZONE MATRIX (default rate %)  [FIX 2 VERIFICATION]")
print("  Expected: '<0.5 Under-rep' and '>1.5 Round-trip' columns HIGHER than '0.8-1.3 Healthy'")
df["gst_zone"] = pd.cut(
    df["gst_turnover_ratio"],
    bins=[0, 0.50, 0.80, 1.30, 1.50, 5.0],
    labels=["<0.5 UR", "0.5-0.8", "0.8-1.3 OK", "1.3-1.5", ">1.5 RT"]
)
gst_matrix = (df.groupby(["cibil_bucket", "gst_zone"], observed=True)[TARGET]
                .mean().mul(100).round(2).unstack())
print(gst_matrix.to_string())

# ── E. gst_anomaly_flag stats ─────────────────────────────────────────────────
sub("GST_ANOMALY_FLAG  [FIX 2 NEW FEATURE]")
flag_tbl = (df.groupby("gst_anomaly_flag")[TARGET]
              .agg(count="count", dr="mean")
              .assign(dr_pct=lambda x: (x["dr"]*100).round(2),
                      pct_of_book=lambda x: (x["count"]/N*100).round(2))
              .drop(columns="dr"))
print(flag_tbl.to_string())

# ── F. New structural features  [FIX 3] ──────────────────────────────────────
sub("LOAN_TENOR_MONTHS by BUSINESS TYPE  [FIX 3 — IFRS 9 readiness]")
tenor_tbl = df.groupby("business_type")["loan_tenor_months"].agg(
    ["mean", "median", "std", "min", "max"]).round(1)
print(tenor_tbl.to_string())

sub("OUTSTANDING_LOANS_COUNT  [FIX 3]")
olc_dr = (df.groupby("outstanding_loans_count")[TARGET]
            .agg(count="count", dr="mean")
            .assign(dr_pct=lambda x: (x["dr"]*100).round(2))
            .drop(columns="dr")
            .head(10))
print(olc_dr.to_string())

sub("PREV_LOAN_WITH_LK  [FIX 3 — repeat-borrower effect]")
prev_tbl = (df.groupby("prev_loan_with_lk")[TARGET]
              .agg(count="count", dr="mean")
              .assign(dr_pct=lambda x: (x["dr"]*100).round(2),
                      pct_of_book=lambda x: (x["count"]/N*100).round(1))
              .drop(columns="dr"))
print(prev_tbl.to_string())

# ── G. Alt-data collinearity check  [FIX 1 verification] ─────────────────────
sub("ALT-DATA COLLINEARITY CHECK  [FIX 1 VERIFICATION]")
print(f"  {'Feature':<35}  {'r_cibil_v1':>11}  {'r_cibil_v2':>11}  "
      f"{'r_default_v1':>12}  {'r_default_v2':>12}  {'delta_r_cibil':>13}")
v1_stats = {
    "utility_payment_history":    (+0.586, -0.274),
    "upi_transaction_velocity":   (+0.386, -0.186),
    "social_media_business_score":(+0.211, -0.112),
    "gst_turnover_ratio":         (+0.229, -0.159),
    "bank_cheque_returns":        (-0.593, +0.334),
    "dti_ratio":                  (-0.667, +0.310),
}
for col, (rc_v1, rd_v1) in v1_stats.items():
    rc_v2, _ = pearsonr(df[col], df["cibil_proxy"])
    rd_v2, _ = pearsonr(df[col], df[TARGET])
    delta = rc_v2 - rc_v1
    ok = "OK" if abs(rc_v2) < abs(rc_v1) else "!!"
    print(f"  {col:<35}  {rc_v1:>+11.3f}  {rc_v2:>+11.3f}  "
          f"{rd_v1:>+12.3f}  {rd_v2:>+12.3f}  {delta:>+13.3f}  {ok}")

# ── H. Marginal AUC of utility BEYOND CIBIL  [FIX 1 key test] ────────────────
sub("MARGINAL AUC OF ALT-DATA BEYOND CIBIL  [FIX 1 KEY TEST]")
print("  In v1: adding utility to CIBIL added ~0 AUC (it was CIBIL repackaged).")
print("  In v2: should add +0.010–0.025 AUC (genuine independent behavioral signal).\n")
y = df[TARGET].values
sc = StandardScaler()

features_seq = [
    ("CIBIL only",                    ["cibil_proxy"]),
    ("CIBIL + utility",               ["cibil_proxy", "utility_payment_history"]),
    ("CIBIL + utility + UPI",         ["cibil_proxy", "utility_payment_history", "upi_transaction_velocity"]),
    ("CIBIL + all alt-data",          ["cibil_proxy", "utility_payment_history",
                                       "upi_transaction_velocity", "gst_turnover_ratio",
                                       "bank_cheque_returns", "social_media_business_score"]),
    ("All numeric excl interest_rate",["cibil_proxy", "dti_ratio", "utility_payment_history",
                                       "upi_transaction_velocity", "gst_turnover_ratio",
                                       "bank_cheque_returns", "social_media_business_score",
                                       "outstanding_loans_count"]),
]
prev_auc = None
for label, cols in features_seq:
    X = sc.fit_transform(df[cols].values)
    lr = LogisticRegression(max_iter=500, C=1.0).fit(X, y)
    auc = roc_auc_score(y, lr.predict_proba(X)[:, 1])
    delta_str = f"  (+{auc - prev_auc:.4f})" if prev_auc is not None else ""
    print(f"  AUC {auc:.4f}{delta_str}  |  {label}")
    prev_auc = auc

# ── I. Quick WoE/IV for all features ─────────────────────────────────────────
sub("WoE/IV COMPARISON — v1 vs v2  (key features)")
iv_v1 = {
    "cibil_proxy":                 1.9035,
    "interest_rate":               1.6255,  # leakage — exclude from model
    "dti_ratio":                   1.1940,
    "utility_payment_history":     0.9214,
    "bank_cheque_returns":         0.7381,
    "upi_transaction_velocity":    0.4574,
    "gst_turnover_ratio":          0.3002,
    "social_media_business_score": 0.1470,
    "business_type":               0.0224,
    "emp_length_months":           0.0108,
    "region":                      0.0070,
    "annual_income_inr":           0.0067,
}

events_tot    = df[TARGET].sum()
nonevents_tot = len(df) - events_tot

def quick_iv(series, target_series, n_bins=10):
    e_tot = target_series.sum()
    ne_tot = len(target_series) - e_tot
    if series.dtype == object or hasattr(series, "cat"):
        bins = series
    else:
        try:
            bins = pd.qcut(series, q=n_bins, duplicates="drop")
        except Exception:
            bins = pd.qcut(series, q=5, duplicates="drop")
    grp = (pd.DataFrame({"b": bins, "t": target_series})
             .groupby("b", observed=True)["t"]
             .agg(total="count", ev="sum")
             .assign(nev=lambda x: x["total"] - x["ev"]))
    grp["ev"]  = grp["ev"].replace(0, 0.5)
    grp["nev"] = grp["nev"].replace(0, 0.5)
    grp["de"]  = grp["ev"]  / e_tot
    grp["dne"] = grp["nev"] / ne_tot
    grp["woe"] = np.log(grp["de"] / grp["dne"])
    grp["iv"]  = (grp["de"] - grp["dne"]) * grp["woe"]
    return grp["iv"].sum()

iv_v1_label = {
    "SUSPICIOUS": lambda iv: iv >= 0.50,
    "STRONG":     lambda iv: 0.30 <= iv < 0.50,
    "MEDIUM":     lambda iv: 0.10 <= iv < 0.30,
    "WEAK":       lambda iv: 0.02 <= iv < 0.10,
    "DISCARD":    lambda iv: iv < 0.02,
}

def iv_band(iv):
    if iv >= 0.50: return "SUSPICIOUS"
    if iv >= 0.30: return "STRONG"
    if iv >= 0.10: return "MEDIUM"
    if iv >= 0.02: return "WEAK"
    return "DISCARD"

print(f"\n  {'Feature':<35}  {'IV_v1':>8}  {'IV_v2':>8}  {'Delta':>8}  {'Band_v2':<12}  {'Note'}")
print("  " + "-"*90)

num_cols_for_iv = [
    "cibil_proxy", "interest_rate", "dti_ratio", "utility_payment_history",
    "bank_cheque_returns", "upi_transaction_velocity", "gst_turnover_ratio",
    "social_media_business_score", "emp_length_months", "annual_income_inr",
    "outstanding_loans_count", "prev_loan_with_lk", "loan_tenor_months",
    "gst_anomaly_flag",
]
cat_cols_for_iv = ["business_type", "region"]

iv_results_v2 = {}
for col in num_cols_for_iv + cat_cols_for_iv:
    iv_results_v2[col] = quick_iv(df[col], df[TARGET])

for col in num_cols_for_iv + cat_cols_for_iv:
    iv2  = iv_results_v2[col]
    iv1  = iv_v1.get(col, None)
    band = iv_band(iv2)
    note = ""
    if col == "interest_rate":     note = "<- LEAKAGE: exclude from PD model"
    elif col in ("outstanding_loans_count", "prev_loan_with_lk",
                 "loan_tenor_months", "gst_anomaly_flag"):
        note = "<- NEW feature"
    if iv1 is not None:
        delta = iv2 - iv1
        print(f"  {col:<35}  {iv1:>8.4f}  {iv2:>8.4f}  {delta:>+8.4f}  {band:<12}  {note}")
    else:
        print(f"  {col:<35}  {'—':>8}  {iv2:>8.4f}  {'—':>8}  {band:<12}  {note}")

# ── J. Feature selection recommendation ──────────────────────────────────────
sub("FEATURE SELECTION FOR WEEK 2 PD MODEL (IV >= 0.02, exclude leakage)")
keep = [c for c in (num_cols_for_iv + cat_cols_for_iv)
        if iv_results_v2[c] >= 0.02 and c != "interest_rate"]
drop = [c for c in (num_cols_for_iv + cat_cols_for_iv)
        if iv_results_v2[c] < 0.02 or c == "interest_rate"]
print(f"  KEEP ({len(keep)})  : {keep}")
print(f"  DROP ({len(drop)})  : {drop}")

# ── K. V1 vs V2 summary ───────────────────────────────────────────────────────
hdr("V1 vs V2 — IMPROVEMENT SUMMARY")
print(f"""
  METRIC                         V1             V2             STATUS
  ─────────────────────────────────────────────────────────────────────────
  Default rate                   9.13%          {overall_dr*100:.2f}%          {"OK" if 8.5 <= overall_dr*100 <= 10.5 else "CHECK"}
  Total features                 14             {df.shape[1]-2}             +4 new features

  Fix 1 — Alt-Data Orthogonalisation:
  utility r_cibil                +0.586         {pearsonr(df.utility_payment_history, df.cibil_proxy)[0]:+.3f}          Target <0.45
  UPI     r_cibil                +0.386         {pearsonr(df.upi_transaction_velocity, df.cibil_proxy)[0]:+.3f}          Target <0.30
  cheques r_cibil                -0.593         {pearsonr(df.bank_cheque_returns, df.cibil_proxy)[0]:+.3f}          Target >-0.50
  utility IV                     0.921          {iv_results_v2["utility_payment_history"]:.3f}          Reduced (less CIBIL repackaging)
  UPI     IV                     0.457          {iv_results_v2["upi_transaction_velocity"]:.3f}          Reduced (genuine incremental lift)

  Fix 2 — GST U-Shaped Risk:
  GST > 1.5 DR (Sub-600 band)    22.9%          {df[(df.gst_turnover_ratio > 1.5) & (df.cibil_proxy < 600)]["default"].mean()*100:.1f}%          Should be HIGHER than healthy (39–45%)
  GST 0.8-1.3 DR (Sub-600 band) 39.7%          {df[(df.gst_turnover_ratio.between(0.8,1.3)) & (df.cibil_proxy < 600)]["default"].mean()*100:.1f}%          Sweet spot (LOWER than round-trip)
  gst_anomaly_flag (new)         —              {gst_anomaly_flag.mean()*100:.1f}% flagged      ~10% book flagged for anomaly

  Fix 3 — IFRS 9 / Basel III Structural Features:
  loan_tenor_months              missing        {df.loan_tenor_months.mean():.1f}m avg         IFRS 9 EL = PD x LGD x EAD enabled
  outstanding_loans_count        missing        {df.outstanding_loans_count.mean():.2f} avg/borrow   Multi-lender leverage captured
  prev_loan_with_lk              missing        {df.prev_loan_with_lk.mean()*100:.1f}% repeat     Near-prime band now splits cleanly
""")

print("  Saved:", OUT_V2)
print("  Done.")
