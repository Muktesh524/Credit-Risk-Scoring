"""
WEEK 4 — POWERBI DATA PREP
============================
Generates pre-aggregated CSV files optimised for the 4-page risk dashboard.
Keeps PowerBI fast by avoiding row-level calculations in DAX where possible.

Outputs (all in pbi_exports/ subfolder):
  pbi_main.csv                — full 60k scored file, trimmed columns
  pbi_portfolio_kpis.csv      — single-row headline KPIs
  pbi_segment_summary.csv     — aggregated by all segment combos
  pbi_heatmap.csv             — region × business_type × cibil_band cross-tab
  pbi_risk_buckets.csv        — risk bucket summary with EL waterfall data
  pbi_stress_scenarios.csv    — 3 scenarios × segment for what-if page
  pbi_scorecard.csv           — WoE scorecard from Week 2 (score bands + DR)
  pbi_cibil_distribution.csv  — score band default rate + approval curves
  pbi_lgd_uncertainty.csv     — LGD point vs downturn vs interval by segment

Run once before opening PowerBI Desktop.
"""

import os, sys, io, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from scipy.special import expit, logit

warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORED   = os.path.join(ROOT, "data",    "msme_loans_scored_final.csv")
SC_CSV   = os.path.join(ROOT, "outputs", "scorecard.csv")
OUT_DIR  = os.path.join(ROOT, "outputs", "pbi_exports")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load scored file ─────────────────────────────────────────────────────────
df = pd.read_csv(SCORED)
print(f"Loaded {len(df):,} rows from scored file")

# Convenience
EAD_UNIT = 1e7   # crore


# ═══════════════════════════════════════════════════════════════════════════
# 1. pbi_main.csv — trimmed 60k for row-level drill-through
#    (PowerBI handles 60k rows easily; keep only dashboard-needed columns)
# ═══════════════════════════════════════════════════════════════════════════
keep_cols = [
    "applicant_id", "cibil_proxy", "cibil_band", "business_type", "region",
    "loan_amount_inr", "loan_tenor_months", "outstanding_loans_count", "dti_ratio",
    "PD", "LGD", "LGD_downturn",
    "EAD_original", "EAD", "CCF",
    "EL", "EL_downturn", "EL_pct_EAD", "ECL_stage3",
    "risk_bucket", "default"
]
main = df[keep_cols].copy()
# Add human-readable columns PowerBI slicers expect
main["PD_pct"]          = (main["PD"]  * 100).round(2)
main["LGD_pct"]         = (main["LGD"] * 100).round(2)
main["LGD_DT_pct"]      = (main["LGD_downturn"] * 100).round(2)
main["EL_lakh"]         = (main["EL"] / 1e5).round(2)
main["EAD_lakh"]        = (main["EAD"] / 1e5).round(2)
main["EL_pct_EAD_disp"] = main["EL_pct_EAD"].round(3)   # already in %
main["defaulted"]       = main["default"].map({1:"Yes", 0:"No"})

path = os.path.join(OUT_DIR, "pbi_main.csv")
main.to_csv(path, index=False)
print(f"  pbi_main.csv                {len(main):,} rows")


# ═══════════════════════════════════════════════════════════════════════════
# 2. pbi_portfolio_kpis.csv — single-row summary for KPI cards
# ═══════════════════════════════════════════════════════════════════════════
# Stress scenarios (inline — same as Week 3 v2 calibrated shocks)
def apply_logit_stress(pd_arr, lgd_arr, ead_arr, logit_shock, lgd_add):
    pd_s  = expit(logit(np.clip(pd_arr, 1e-7, 1-1e-7)) + logit_shock)
    lgd_s = np.clip(lgd_arr + lgd_add, 0.05, 0.97)
    return (pd_s * lgd_s * ead_arr).sum()

el_base   = df["EL"].sum()
el_adv    = apply_logit_stress(df["PD"].values, df["LGD"].values, df["EAD"].values, 0.28, 0.05)
el_severe = apply_logit_stress(df["PD"].values, df["LGD"].values, df["EAD"].values, 0.55, 0.10)

# Approval rate metrics (top 85% by score = lowest 85% by PD)
thresh_85 = df["PD"].quantile(0.85)
approved  = df[df["PD"] <= thresh_85]

kpis = pd.DataFrame([{
    # Model metrics
    "model_auc":             0.8859,
    "model_gini":            0.7718,
    "model_ks":              0.6110,
    # Portfolio
    "total_accounts":        len(df),
    "total_ead_cr":          round(df["EAD"].sum() / EAD_UNIT, 2),
    "total_ead_orig_cr":     round(df["EAD_original"].sum() / EAD_UNIT, 2),
    "mean_ccf_pct":          round(df["CCF"].mean() * 100, 2),
    "mean_pd_pct":           round(df["PD"].mean() * 100, 3),
    "mean_lgd_pct":          round(df["LGD"].mean() * 100, 2),
    "mean_lgd_dt_pct":       round(df["LGD_downturn"].mean() * 100, 2),
    "actual_dr_pct":         round(df["default"].mean() * 100, 3),
    # EL
    "total_el_cr":           round(df["EL"].sum() / EAD_UNIT, 2),
    "total_el_dt_cr":        round(df["EL_downturn"].sum() / EAD_UNIT, 2),
    "el_pct_ead":            round(df["EL"].sum() / df["EAD"].sum() * 100, 3),
    "ecl_stage3_cr":         round(df["ECL_stage3"].sum() / EAD_UNIT, 2),
    # Stress
    "el_adverse_cr":         round(el_adv / EAD_UNIT, 2),
    "el_severe_cr":          round(el_severe / EAD_UNIT, 2),
    "stress_adv_pct":        round((el_adv / el_base - 1) * 100, 1),
    "stress_severe_pct":     round((el_severe / el_base - 1) * 100, 1),
    # Capital
    "irb_capital_cr":        354.03,   # from Week 3 v2
    "std_capital_cr":        234.79,
    "irb_rwa_cr":            4425.33,
    # Approval
    "approval_rate_85pct":   85.0,
    "dr_at_85pct_approval":  round(approved["default"].mean() * 100, 3),
    "el_at_85pct_cr":        round(approved["EL"].sum() / EAD_UNIT, 2),
}])

path = os.path.join(OUT_DIR, "pbi_portfolio_kpis.csv")
kpis.to_csv(path, index=False)
print(f"  pbi_portfolio_kpis.csv      1 row (KPI card values)")


# ═══════════════════════════════════════════════════════════════════════════
# 3. pbi_segment_summary.csv — all segment combinations for slicers
# ═══════════════════════════════════════════════════════════════════════════
def segment_agg(df, cols):
    g = (df.groupby(cols, observed=True)
           .agg(
               n=("PD", "size"),
               defaults=("default", "sum"),
               ead_cr=("EAD",        lambda x: x.sum() / EAD_UNIT),
               el_cr=("EL",          lambda x: x.sum() / EAD_UNIT),
               el_dt_cr=("EL_downturn", lambda x: x.sum() / EAD_UNIT),
               ecl3_cr=("ECL_stage3", lambda x: x.sum() / EAD_UNIT),
               avg_pd=("PD",          "mean"),
               avg_lgd=("LGD",        "mean"),
               avg_lgd_dt=("LGD_downturn", "mean"),
               avg_ccf=("CCF",        "mean"),
               avg_tenor=("loan_tenor_months", "mean"),
           )
           .assign(
               actual_dr_pct  = lambda x: (x["defaults"] / x["n"] * 100).round(3),
               el_pct_ead     = lambda x: (x["el_cr"] / x["ead_cr"] * 100).round(3),
               avg_pd_pct     = lambda x: (x["avg_pd"] * 100).round(3),
               avg_lgd_pct    = lambda x: (x["avg_lgd"] * 100).round(2),
               avg_lgd_dt_pct = lambda x: (x["avg_lgd_dt"] * 100).round(2),
               avg_ccf_pct    = lambda x: (x["avg_ccf"] * 100).round(2),
           )
           .drop(columns=["avg_pd","avg_lgd","avg_lgd_dt","avg_ccf"])
           .round({"ead_cr":2,"el_cr":2,"el_dt_cr":2,"ecl3_cr":2,"avg_tenor":1})
           .reset_index()
    )
    return g

seg = segment_agg(df, ["cibil_band","business_type","region","risk_bucket"])
path = os.path.join(OUT_DIR, "pbi_segment_summary.csv")
seg.to_csv(path, index=False)
print(f"  pbi_segment_summary.csv     {len(seg):,} rows (all dimension combos)")


# ═══════════════════════════════════════════════════════════════════════════
# 4. pbi_heatmap.csv — region × business_type for the heatmap visuals
# ═══════════════════════════════════════════════════════════════════════════
heat = segment_agg(df, ["region","business_type"])
path = os.path.join(OUT_DIR, "pbi_heatmap.csv")
heat.to_csv(path, index=False)
print(f"  pbi_heatmap.csv             {len(heat):,} rows (region × business_type)")

# Also: CIBIL × business_type heatmap
heat2 = segment_agg(df, ["cibil_band","business_type"])
path2 = os.path.join(OUT_DIR, "pbi_cibil_bt_heatmap.csv")
heat2.to_csv(path2, index=False)
print(f"  pbi_cibil_bt_heatmap.csv    {len(heat2):,} rows (CIBIL × business_type)")


# ═══════════════════════════════════════════════════════════════════════════
# 5. pbi_risk_buckets.csv — waterfall data for EL decomposition
# ═══════════════════════════════════════════════════════════════════════════
rb = segment_agg(df, ["risk_bucket"])
rb["el_cumulative_cr"] = rb["el_cr"].cumsum()
rb["el_pct_total"]     = (rb["el_cr"] / rb["el_cr"].sum() * 100).round(2)
# Waterfall: show EL, EL_downturn, ECL_stage3 side-by-side per bucket
path = os.path.join(OUT_DIR, "pbi_risk_buckets.csv")
rb.to_csv(path, index=False)
print(f"  pbi_risk_buckets.csv        {len(rb):,} rows (EL waterfall data)")


# ═══════════════════════════════════════════════════════════════════════════
# 6. pbi_stress_scenarios.csv — pre-computed stress for all segments
#    Used by Stress Testing page slicers (avoids complex DAX sigmoid calc)
# ═══════════════════════════════════════════════════════════════════════════
scenarios = [
    ("Baseline",                0.00, 0.00),
    ("Adverse (+300bps)",       0.28, 0.05),
    ("Severely Adverse (+500bps)", 0.55, 0.10),
]

stress_rows = []
for scen_name, ls, la in scenarios:
    pd_s  = expit(logit(np.clip(df["PD"].values, 1e-7, 1-1e-7)) + ls)
    lgd_s = np.clip(df["LGD"].values + la, 0.05, 0.97)
    el_s  = pd_s * lgd_s * df["EAD"].values
    tmp   = df[["business_type","region","cibil_band","risk_bucket"]].copy()
    tmp["el_stressed"] = el_s
    tmp["pd_stressed"] = pd_s
    tmp["lgd_stressed"] = lgd_s

    for dims, sub in [
        (["scenario","business_type"], tmp.assign(scenario=scen_name).groupby(["scenario","business_type"],observed=True)),
        (["scenario","region"],        tmp.assign(scenario=scen_name).groupby(["scenario","region"],       observed=True)),
        (["scenario","cibil_band"],    tmp.assign(scenario=scen_name).groupby(["scenario","cibil_band"],   observed=True)),
    ]:
        for key, grp in sub:
            row = {"scenario": scen_name}
            row[dims[1]] = key[1] if isinstance(key, tuple) else key
            row["dimension"] = dims[1]
            row["el_stressed_cr"] = round(grp["el_stressed"].sum() / EAD_UNIT, 3)
            row["avg_pd_stressed"] = round(grp["pd_stressed"].mean() * 100, 3)
            row["avg_lgd_stressed"] = round(grp["lgd_stressed"].mean() * 100, 2)
            stress_rows.append(row)

# Portfolio total per scenario
for scen_name, ls, la in scenarios:
    pd_s  = expit(logit(np.clip(df["PD"].values, 1e-7, 1-1e-7)) + ls)
    lgd_s = np.clip(df["LGD"].values + la, 0.05, 0.97)
    el_s  = (pd_s * lgd_s * df["EAD"].values).sum()
    stress_rows.append({
        "scenario": scen_name, "dimension": "portfolio", "segment": "TOTAL",
        "el_stressed_cr": round(el_s / EAD_UNIT, 2),
        "avg_pd_stressed": round(pd_s.mean() * 100, 3),
        "avg_lgd_stressed": round(lgd_s.mean() * 100, 2),
    })

stress_df = pd.DataFrame(stress_rows).fillna("")
path = os.path.join(OUT_DIR, "pbi_stress_scenarios.csv")
stress_df.to_csv(path, index=False)
print(f"  pbi_stress_scenarios.csv    {len(stress_df):,} rows (stress × segment)")


# ═══════════════════════════════════════════════════════════════════════════
# 7. pbi_scorecard.csv — score bands + DR for Scorecard page
#    Uses the WoE scorecard from Week 2; add risk interpretation
# ═══════════════════════════════════════════════════════════════════════════
try:
    sc = pd.read_csv(SC_CSV)
    # Pivot to one row per feature (iv_total per feature)
    sc_summary = (sc.groupby("feature")
                    .agg(bins=("bin","count"),
                         max_points=("points","max"), min_points=("points","min"),
                         avg_beta=("beta","first"), point_range=("points", lambda x: x.max()-x.min()))
                    .sort_values("point_range", ascending=False)
                    .reset_index())
    path = os.path.join(OUT_DIR, "pbi_scorecard_summary.csv")
    sc_summary.to_csv(path, index=False)
    # Full scorecard detail (all bins × all features — for drill-down)
    path2 = os.path.join(OUT_DIR, "pbi_scorecard_detail.csv")
    sc.to_csv(path2, index=False)
    print(f"  pbi_scorecard_summary.csv   {len(sc_summary)} features")
    print(f"  pbi_scorecard_detail.csv    {len(sc)} bins")
except Exception as e:
    print(f"  [WARN] scorecard.csv not found: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# 8. pbi_approval_curve.csv — approval rate × default rate (for P1 overview)
# ═══════════════════════════════════════════════════════════════════════════
df_sorted = df.sort_values("PD", ascending=True).reset_index(drop=True)
N = len(df_sorted)
rows_ac = []
for pct in np.arange(0.05, 1.001, 0.05):
    k = int(round(pct * N))
    sub = df_sorted.head(k)
    rows_ac.append({
        "approval_rate_pct": round(pct * 100, 1),
        "n_approved":        k,
        "dr_approved_pct":   round(sub["default"].mean() * 100, 3),
        "el_cr":             round(sub["EL"].sum() / EAD_UNIT, 2),
        "pct_defaults_captured_in_decline":
            round((df["default"].sum() - sub["default"].sum()) / df["default"].sum() * 100, 2),
    })
ac_df = pd.DataFrame(rows_ac)
path = os.path.join(OUT_DIR, "pbi_approval_curve.csv")
ac_df.to_csv(path, index=False)
print(f"  pbi_approval_curve.csv      {len(ac_df):,} rows (approval vs DR curve)")


# ═══════════════════════════════════════════════════════════════════════════
# 9. pbi_lgd_bands.csv — LGD point vs downturn by segment (Page 2)
# ═══════════════════════════════════════════════════════════════════════════
lgd_segs = []
for dim, vals in [
    ("business_type", df["business_type"].unique()),
    ("region",        df["region"].unique()),
    ("cibil_band",    df["cibil_band"].dropna().unique()),
    ("risk_bucket",   BUCKET := df["risk_bucket"].dropna().unique()),
]:
    for v in vals:
        sub = df[df[dim] == v]
        if len(sub) == 0: continue
        lgd_segs.append({
            "dimension":   dim,
            "segment":     str(v),
            "n":           len(sub),
            "lgd_pt_pct":  round(sub["LGD"].mean() * 100, 2),
            "lgd_dt_pct":  round(sub["LGD_downturn"].mean() * 100, 2),
            "lgd_lo_pct":  round(sub["LGD_lower_90"].mean() * 100, 2),
            "lgd_hi_pct":  round(sub["LGD_upper_90"].mean() * 100, 2),
            "el_cr":       round(sub["EL"].sum() / EAD_UNIT, 2),
            "el_dt_cr":    round(sub["EL_downturn"].sum() / EAD_UNIT, 2),
        })
lgd_df = pd.DataFrame(lgd_segs)
path = os.path.join(OUT_DIR, "pbi_lgd_bands.csv")
lgd_df.to_csv(path, index=False)
print(f"  pbi_lgd_bands.csv           {len(lgd_df):,} rows (LGD PI bands by segment)")


# ═══════════════════════════════════════════════════════════════════════════
# DONE
# ═══════════════════════════════════════════════════════════════════════════
print(f"\nAll exports saved to: {OUT_DIR}")
print("Import order in PowerBI Desktop:")
print("  1. pbi_main.csv                (primary fact table)")
print("  2. pbi_portfolio_kpis.csv      (KPI cards)")
print("  3. pbi_segment_summary.csv     (all segment slicers)")
print("  4. pbi_heatmap.csv             (P2 region x BT heatmap)")
print("  5. pbi_cibil_bt_heatmap.csv    (P2 CIBIL x BT heatmap)")
print("  6. pbi_risk_buckets.csv        (P1 waterfall)")
print("  7. pbi_stress_scenarios.csv    (P3 stress page)")
print("  8. pbi_approval_curve.csv      (P1 approval curve)")
print("  9. pbi_lgd_bands.csv           (P2 LGD uncertainty)")
print(" 10. pbi_scorecard_summary.csv   (P4 scorecard)")
print(" 11. pbi_scorecard_detail.csv    (P4 bin drill-down)")
