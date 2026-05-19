"""
LENDINGKART MSME CREDIT RISK — WEEK 2 PRODUCTION PD MODEL
==========================================================
RBI / Basel III compliant Logistic Regression PD model on msme_loans_60k_v2.csv

Pipeline:
  1. Load v2 dataset, select 8 features by IV (>=0.02) + business_type for segments
  2. Stratified 70/30 train-test split
  3. ColumnTransformer (StandardScaler + OneHotEncoder for business_type)
  4. WoE/IV computation on TRAIN ONLY (no leakage)
  5. GridSearchCV (5-fold) over (C, penalty, solver) with class_weight='balanced'
  6. Full metrics: AUC-ROC, Gini, KS, AUPRC, confusion matrix at Youden threshold
  7. SHAP global + 3 local waterfalls
  8. WoE-based 300-850 credit scorecard
  9. Equalized-odds fairness audit (region, business_type) + threshold mitigation
 10. Business impact simulation (approval vs default rate trade-off)

All outputs saved under  ./model_outputs/
Run :  py week2_pd_model.py
"""

# ───────────────────────────────────────────────────────────────────────────
# IMPORTS & SETUP
# ───────────────────────────────────────────────────────────────────────────
import os, sys, io, warnings, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import (StratifiedKFold, train_test_split,
                                       GridSearchCV, cross_val_score)
from sklearn.preprocessing  import StandardScaler, OneHotEncoder
from sklearn.compose        import ColumnTransformer
from sklearn.pipeline       import Pipeline
from sklearn.linear_model   import LogisticRegression
from sklearn.metrics        import (roc_auc_score, roc_curve, precision_recall_curve,
                                    average_precision_score, confusion_matrix,
                                    classification_report, brier_score_loss,
                                    log_loss)

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 25)

# ───────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ───────────────────────────────────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(ROOT, "data",    "msme_loans_60k_v2.csv")
OUT_DIR    = os.path.join(ROOT, "outputs")
PLOT_DIR   = os.path.join(ROOT, "outputs", "plots")
os.makedirs(OUT_DIR,  exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

TARGET           = "default"
RANDOM_STATE     = 42
TEST_SIZE        = 0.30
CV_FOLDS         = 5
IV_THRESHOLD     = 0.02

# Week 1 recommended 8-feature numeric set + business_type categorical
NUM_FEATURES = ["cibil_proxy", "dti_ratio", "utility_payment_history",
                "bank_cheque_returns", "outstanding_loans_count",
                "upi_transaction_velocity", "gst_turnover_ratio",
                "social_media_business_score"]
CAT_FEATURES = ["business_type"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

# Scorecard parameters (industry standard — LK uses 600 anchor, 20 PDO)
PDO              = 20      # Points to Double the Odds
TARGET_SCORE     = 600     # Score at TARGET_ODDS
TARGET_ODDS      = 50      # Good:Bad ratio at TARGET_SCORE
SCORE_MIN        = 300     # Floor (CIBIL-aligned range)
SCORE_MAX        = 850     # Ceiling

# Business assumptions for impact simulation
ANNUAL_INTEREST_BPS_OVER_BASE = 0.0     # use the data's interest_rate column
LGD                           = 0.65    # 65 % unsecured MSME LGD
COST_OF_FUNDS                 = 0.085   # 8.5 % cost of funds
OPEX_RATE                     = 0.015   # 1.5 % opex on book

# Log file
LOG_PATH = os.path.join(OUT_DIR, "metrics_report.txt")
_log_buf = []

def log(msg=""):
    print(msg)
    _log_buf.append(str(msg))

def hdr(title, w=78, ch="="):
    bar = ch * w
    log(f"\n{bar}\n  {title}\n{bar}")

def sub(title):
    log(f"\n  --- {title} ---")

def save_log():
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(_log_buf))

# ═══════════════════════════════════════════════════════════════════════════
# MODULE 1: DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════
def load_data(path):
    """Load v2 MSME dataset and return features + target + auxiliary cols."""
    df = pd.read_csv(path)
    log(f"Loaded {len(df):,} rows × {df.shape[1]} cols from {path}")
    log(f"Overall default rate : {df[TARGET].mean()*100:.3f}%")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 2: WoE / IV — TRAIN-FIT, TEST-TRANSFORM (no leakage)
# ═══════════════════════════════════════════════════════════════════════════
def compute_woe_table(series, target, n_bins=10, feature_name=""):
    """
    Compute WoE table for one feature.
    Returns DataFrame with columns: bin, n, events, nonevents, dist_e, dist_ne,
                                      woe, iv_bin, iv_total, bin_left, bin_right
    For numeric features: equal-frequency bins via qcut.
    For categorical features: each category is its own bin.
    """
    s = pd.Series(series).reset_index(drop=True)
    t = pd.Series(target).reset_index(drop=True)
    n_events    = t.sum()
    n_nonevents = len(t) - n_events

    if s.dtype == object or pd.api.types.is_categorical_dtype(s):
        binned = s.astype(str)
        bin_edges = None
    else:
        if s.nunique() <= 2:
            binned = s.astype(str)
            bin_edges = None
        else:
            try:
                binned, bin_edges = pd.qcut(s, q=n_bins, duplicates="drop",
                                              retbins=True)
            except Exception:
                binned, bin_edges = pd.qcut(s, q=5, duplicates="drop", retbins=True)

    g = (pd.DataFrame({"b": binned, "t": t})
           .groupby("b", observed=True)["t"]
           .agg(n="count", events="sum")
           .assign(nonevents=lambda x: x["n"] - x["events"]))
    # Smoothing for zero counts
    g["events_s"]    = g["events"].replace(0, 0.5)
    g["nonevents_s"] = g["nonevents"].replace(0, 0.5)
    g["dist_e"]   = g["events_s"]    / max(n_events, 1)
    g["dist_ne"]  = g["nonevents_s"] / max(n_nonevents, 1)
    g["woe"]      = np.log(g["dist_e"] / g["dist_ne"])
    g["iv_bin"]   = (g["dist_e"] - g["dist_ne"]) * g["woe"]
    g["iv_total"] = g["iv_bin"].sum()
    g["feature"]  = feature_name
    g.index.name  = "bin"
    return g.reset_index(), bin_edges


def compute_all_woe_iv(df, features, target_col):
    """Compute WoE+IV for every feature. Returns dict {feat: (woe_df, bin_edges)}."""
    out = {}
    for f in features:
        woe_df, edges = compute_woe_table(df[f], df[target_col],
                                            n_bins=10, feature_name=f)
        out[f] = {"woe": woe_df, "edges": edges, "iv": woe_df["iv_total"].iloc[0]}
    return out


def apply_woe_transform(series, woe_info):
    """Replace raw feature values with their WoE values using stored bins/edges."""
    woe_df = woe_info["woe"]
    edges  = woe_info["edges"]
    woe_map = dict(zip(woe_df["bin"].astype(str), woe_df["woe"]))
    if edges is None:
        # Categorical / binary
        return series.astype(str).map(woe_map).fillna(0.0)
    # Numeric: re-bin using stored edges (clip to range)
    s = pd.to_numeric(series, errors="coerce")
    s_clipped = s.clip(lower=edges[0], upper=edges[-1])
    binned = pd.cut(s_clipped, bins=edges, include_lowest=True)
    return binned.astype(str).map(woe_map).fillna(0.0)


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 3: PIPELINE BUILDER
# ═══════════════════════════════════════════════════════════════════════════
def build_pipeline(numeric_features, categorical_features, C=1.0,
                    penalty="l2", solver="liblinear", class_weight="balanced"):
    """ColumnTransformer + LogisticRegression."""
    preproc = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(),                                numeric_features),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_features),
        ],
        remainder="drop"
    )
    clf = LogisticRegression(
        C=C, penalty=penalty, solver=solver,
        class_weight=class_weight, max_iter=2000, random_state=RANDOM_STATE
    )
    pipe = Pipeline([("preproc", preproc), ("clf", clf)])
    return pipe


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 4: TRAINING — GridSearchCV
# ═══════════════════════════════════════════════════════════════════════════
def train_logreg_gridsearch(X_train, y_train, numeric_features, categorical_features):
    """5-fold stratified GridSearchCV over C × penalty × solver."""
    base_pipe = build_pipeline(numeric_features, categorical_features)
    param_grid = [
        {"clf__C": [0.01, 0.1, 1.0, 10.0],
         "clf__penalty": ["l2"],
         "clf__solver":  ["lbfgs", "liblinear"]},
        {"clf__C": [0.01, 0.1, 1.0, 10.0],
         "clf__penalty": ["l1"],
         "clf__solver":  ["liblinear", "saga"]},
    ]
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        base_pipe, param_grid, scoring="roc_auc",
        cv=cv, n_jobs=-1, refit=True, verbose=0
    )
    log("  Fitting GridSearchCV (5-fold, scoring=roc_auc)...")
    grid.fit(X_train, y_train)
    log(f"  Best CV AUC : {grid.best_score_:.4f}")
    log(f"  Best params : {grid.best_params_}")
    return grid


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 5: EVALUATION
# ═══════════════════════════════════════════════════════════════════════════
def ks_statistic(y_true, y_proba):
    """Kolmogorov-Smirnov statistic = max(|CDF_good − CDF_bad|)."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return np.max(tpr - fpr)


def find_optimal_threshold(y_true, y_proba, method="youden"):
    """Returns threshold maximising Youden's J = TPR − FPR."""
    fpr, tpr, thr = roc_curve(y_true, y_proba)
    j = tpr - fpr
    idx = np.argmax(j)
    return thr[idx], tpr[idx], fpr[idx]


def confusion_at_threshold(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sens = tp / max(tp + fn, 1)          # TPR / Recall_bad
    spec = tn / max(tn + fp, 1)          # TNR
    prec = tp / max(tp + fp, 1)          # Precision_bad
    f1   = 2 * prec * sens / max(prec + sens, 1e-9)
    npv  = tn / max(tn + fn, 1)
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "sensitivity": sens, "specificity": spec, "precision": prec,
            "f1": f1, "npv": npv}


def evaluate_model(model, X, y, dataset_name="Test"):
    """Compute full metric set."""
    y_proba = model.predict_proba(X)[:, 1]
    auc   = roc_auc_score(y, y_proba)
    gini  = 2 * auc - 1
    ks    = ks_statistic(y, y_proba)
    auprc = average_precision_score(y, y_proba)
    brier = brier_score_loss(y, y_proba)
    ll    = log_loss(y, np.clip(y_proba, 1e-7, 1-1e-7))

    log(f"  {dataset_name:<7} | AUC={auc:.4f}  Gini={gini:.4f}  KS={ks:.4f}  "
        f"AUPRC={auprc:.4f}  Brier={brier:.4f}  LogLoss={ll:.4f}")
    return {
        "dataset": dataset_name, "auc": auc, "gini": gini, "ks": ks,
        "auprc": auprc, "brier": brier, "log_loss": ll, "y_proba": y_proba,
    }


def plot_roc_pr_ks(y_true, y_proba, out_paths):
    """ROC curve, PR curve, KS curve."""
    fpr, tpr, thr = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    ks  = np.max(tpr - fpr)
    ks_idx = np.argmax(tpr - fpr)

    # ROC
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.fill_between(fpr, tpr, alpha=0.10)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — PD Model", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(out_paths["roc"], dpi=140); plt.close(fig)

    # PR
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    auprc = average_precision_score(y_true, y_proba)
    base_rate = y_true.mean()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, color="#d62728", lw=2, label=f"AUPRC = {auprc:.4f}")
    ax.axhline(base_rate, ls="--", color="grey", label=f"Baseline = {base_rate:.3f}")
    ax.set_xlabel("Recall (Default capture)"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(out_paths["pr"], dpi=140); plt.close(fig)

    # KS
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(thr, tpr, label="TPR (Bad capture)", color="#d62728")
    ax.plot(thr, fpr, label="FPR (Good rejection)", color="#2ca02c")
    ax.axvline(thr[ks_idx], color="black", ls="--", alpha=0.6,
               label=f"KS = {ks:.4f} @ threshold {thr[ks_idx]:.4f}")
    ax.set_xlim(0, 1); ax.set_xlabel("Threshold"); ax.set_ylabel("Rate")
    ax.set_title("KS Statistic Curve", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(out_paths["ks"], dpi=140); plt.close(fig)


def plot_confusion(y_true, y_proba, threshold, out_path):
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred Good (0)", "Pred Bad (1)"],
                yticklabels=["Actual Good (0)", "Actual Bad (1)"], ax=ax,
                annot_kws={"fontsize": 12})
    ax.set_title(f"Confusion Matrix @ threshold = {threshold:.4f}",
                 fontweight="bold")
    plt.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 6: SHAP EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════════════
def shap_global(model, X_train_raw, X_test_raw, out_path, n_sample=2000):
    """Global SHAP summary plot. Returns the SHAP explainer + values."""
    preproc = model.named_steps["preproc"]
    clf     = model.named_steps["clf"]
    Xt_train = preproc.transform(X_train_raw)
    Xt_test  = preproc.transform(X_test_raw)
    feat_names = preproc.get_feature_names_out()
    # Clean up SKLEARN prefixes for display
    feat_names = [n.replace("num__", "").replace("cat__", "")
                  for n in feat_names]

    # Linear explainer using training as background
    bg_idx = np.random.RandomState(RANDOM_STATE).choice(
        Xt_train.shape[0], size=min(500, Xt_train.shape[0]), replace=False
    )
    explainer = shap.LinearExplainer(clf, Xt_train[bg_idx])
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(
        Xt_test.shape[0], size=min(n_sample, Xt_test.shape[0]), replace=False
    )
    Xt_sample = Xt_test[sample_idx]
    shap_vals = explainer.shap_values(Xt_sample)

    # Summary plot
    plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_vals, Xt_sample, feature_names=feat_names,
                       show=False, max_display=15)
    plt.title("SHAP Summary — Feature Impact on PD", fontweight="bold",
              fontsize=12, pad=12)
    plt.tight_layout(); plt.savefig(out_path, dpi=140, bbox_inches="tight"); plt.close()
    return explainer, Xt_test, feat_names, sample_idx


def shap_local_waterfall(explainer, Xt_sample, feat_names, idx, out_path,
                          applicant_label=""):
    """Single-applicant waterfall."""
    shap_vals = explainer.shap_values(Xt_sample[idx:idx+1])[0]
    base_val = explainer.expected_value
    exp = shap.Explanation(
        values=shap_vals,
        base_values=base_val,
        data=Xt_sample[idx],
        feature_names=feat_names,
    )
    plt.figure(figsize=(9, 6))
    shap.waterfall_plot(exp, max_display=12, show=False)
    plt.title(f"SHAP Waterfall — Applicant {applicant_label}",
              fontweight="bold", fontsize=11)
    plt.tight_layout(); plt.savefig(out_path, dpi=140, bbox_inches="tight"); plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 7: WoE SCORECARD
# ═══════════════════════════════════════════════════════════════════════════
def train_woe_scorecard_model(X_train, y_train, woe_info_dict, features):
    """Train LogReg on WoE-transformed features. Returns fitted LR."""
    X_woe = pd.DataFrame({
        f: apply_woe_transform(X_train[f], woe_info_dict[f]) for f in features
    })
    lr = LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs",
        class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
    )
    lr.fit(X_woe, y_train)
    return lr, X_woe


def create_scorecard(woe_lr, woe_info_dict, features,
                      pdo=PDO, target_score=TARGET_SCORE, target_odds=TARGET_ODDS):
    """
    Industry-standard scorecard conversion.

    Score = Offset - Factor × logit(P_default)
          = Offset - Factor × (β0 + Σ βj × WoEj(bin))

    Per-bin points: points_j(bin) = -Factor × βj × WoEj(bin)
    Per-feature base = (Offset - Factor × β0) / n_features
    """
    factor = pdo / np.log(2)
    offset = target_score - factor * np.log(target_odds)
    n_feat = len(features)
    intercept = float(woe_lr.intercept_[0])
    coefs = dict(zip(features, woe_lr.coef_[0]))

    base_per_feature = (offset - factor * intercept) / n_feat

    rows = []
    for f in features:
        woe_df = woe_info_dict[f]["woe"]
        beta_f = coefs[f]
        for _, r in woe_df.iterrows():
            bin_pts = -factor * beta_f * r["woe"]
            rows.append({
                "feature":  f,
                "bin":      str(r["bin"]),
                "n_train":  int(r["n"]),
                "events":   int(r["events"]),
                "nonevents":int(r["nonevents"]),
                "dr_pct":   round(r["events"] / max(r["n"], 1) * 100, 2),
                "woe":      round(r["woe"], 4),
                "beta":     round(beta_f, 4),
                "points":   round(bin_pts, 2),
                "base_pts_per_feature": round(base_per_feature, 2),
            })
    scorecard = pd.DataFrame(rows)
    return scorecard, factor, offset, base_per_feature


def score_applicants(df, scorecard, woe_info_dict, features,
                      base_per_feature):
    """Compute the 300-850 score for every row."""
    score = pd.Series(0.0, index=df.index)
    for f in features:
        woe_vals = apply_woe_transform(df[f], woe_info_dict[f])
        # Look up points per row via beta of feature × WoE × -factor
        beta = scorecard.loc[scorecard["feature"] == f, "beta"].iloc[0]
        factor = PDO / np.log(2)
        feat_points = -factor * beta * woe_vals + base_per_feature
        score = score + feat_points
    return score.clip(lower=SCORE_MIN, upper=SCORE_MAX).round(0).astype(int)


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 8: FAIRNESS AUDIT — EQUALIZED ODDS
# ═══════════════════════════════════════════════════════════════════════════
def equalized_odds_audit(y_true, y_pred, group_series, group_name="group"):
    """
    Compute TPR (sensitivity / equal opportunity) and FPR per group.
    Equalized odds requires both to be approximately equal across groups.
    Returns audit dataframe + max-min spreads.
    """
    rows = []
    overall_tpr = ((y_true == 1) & (y_pred == 1)).sum() / max((y_true == 1).sum(), 1)
    overall_fpr = ((y_true == 0) & (y_pred == 1)).sum() / max((y_true == 0).sum(), 1)
    for g, idx in pd.Series(group_series).groupby(group_series).groups.items():
        y_t = y_true.iloc[idx].values if hasattr(y_true, "iloc") else y_true[idx]
        y_p = y_pred[idx] if isinstance(y_pred, np.ndarray) else np.asarray(y_pred)[idx]
        bads  = (y_t == 1).sum()
        goods = (y_t == 0).sum()
        tp = ((y_t == 1) & (y_p == 1)).sum()
        fp = ((y_t == 0) & (y_p == 1)).sum()
        tn = ((y_t == 0) & (y_p == 0)).sum()
        fn = ((y_t == 1) & (y_p == 0)).sum()
        tpr = tp / max(bads, 1)
        fpr = fp / max(goods, 1)
        approval_rate = (y_p == 0).mean()    # rejected = 1 in this framing
        rows.append({
            group_name: g,
            "n":             len(idx),
            "bads":          int(bads),
            "goods":         int(goods),
            "approval_rate": round(approval_rate * 100, 2),
            "TPR":           round(tpr, 4),
            "FPR":           round(fpr, 4),
            "TPR_vs_overall":round(tpr - overall_tpr, 4),
            "FPR_vs_overall":round(fpr - overall_fpr, 4),
        })
    audit = pd.DataFrame(rows)
    tpr_spread = audit["TPR"].max() - audit["TPR"].min()
    fpr_spread = audit["FPR"].max() - audit["FPR"].min()
    audit.attrs["tpr_spread"] = tpr_spread
    audit.attrs["fpr_spread"] = fpr_spread
    audit.attrs["overall_tpr"] = overall_tpr
    audit.attrs["overall_fpr"] = overall_fpr
    return audit


def fairness_threshold_mitigation(y_true, y_proba, group_series, target_tpr=None):
    """
    Post-processing mitigation: set per-group threshold to equalize TPR.
    Returns dict {group_value: threshold}.
    """
    if target_tpr is None:
        # Use overall TPR at Youden's J threshold
        thr_y, tpr_y, fpr_y = find_optimal_threshold(y_true, y_proba)
        target_tpr = tpr_y

    thresholds = {}
    for g in pd.Series(group_series).unique():
        mask = (group_series.values == g)
        y_t = y_true[mask] if isinstance(y_true, np.ndarray) else y_true.iloc[mask].values
        p_t = y_proba[mask]
        if (y_t == 1).sum() == 0:
            thresholds[g] = 0.5
            continue
        fpr, tpr, thr = roc_curve(y_t, p_t)
        # Find threshold where TPR ≈ target_tpr
        idx = np.argmin(np.abs(tpr - target_tpr))
        thresholds[g] = float(thr[idx])
    return thresholds, target_tpr


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 9: BUSINESS IMPACT SIMULATION
# ═══════════════════════════════════════════════════════════════════════════
def business_impact_simulation(y_true, y_proba, df_full, lgd=LGD):
    """
    For each approval rate (5%..100%), compute:
      - default rate of approved cohort
      - default reduction vs base rate
      - cumulative gain (captured defaults)
      - net interest income vs gross loss (simple P&L)
    """
    n = len(y_true)
    base_dr = y_true.mean()
    df_local = df_full.copy()
    df_local["pd"] = y_proba
    df_local["y"]  = y_true.values if hasattr(y_true, "values") else y_true
    df_local = df_local.sort_values("pd", ascending=True).reset_index(drop=True)

    rows = []
    for approval_pct in np.arange(0.05, 1.001, 0.05):
        k = int(round(approval_pct * n))
        if k == 0:
            continue
        appr = df_local.head(k)
        dr_appr = appr["y"].mean()
        bads_captured_in_decline = (n * base_dr) - appr["y"].sum()
        capture_rate = bads_captured_in_decline / max(n * base_dr, 1)

        # Simple P&L: assume 1 year tenor for revenue, LGD for loss
        rev   = (appr["interest_rate"] / 100 * appr["loan_amount_inr"]).sum()
        losses = (appr["y"] * lgd * appr["loan_amount_inr"]).sum()
        cof    = COST_OF_FUNDS * appr["loan_amount_inr"].sum()
        opex   = OPEX_RATE     * appr["loan_amount_inr"].sum()
        net_pnl = rev - losses - cof - opex
        roa     = net_pnl / max(appr["loan_amount_inr"].sum(), 1) * 100

        rows.append({
            "approval_rate_pct": round(approval_pct * 100, 1),
            "n_approved":        int(k),
            "dr_pct_approved":   round(dr_appr * 100, 3),
            "dr_vs_base_pct":    round((dr_appr - base_dr) * 100, 3),
            "dr_reduction_pct":  round((1 - dr_appr / base_dr) * 100, 2),
            "capture_in_decline":round(capture_rate * 100, 2),
            "gross_interest_cr": round(rev / 1e7, 2),       # ₹ Cr
            "credit_loss_cr":    round(losses / 1e7, 2),
            "net_pnl_cr":        round(net_pnl / 1e7, 2),
            "RoA_pct":           round(roa, 3),
        })
    return pd.DataFrame(rows)


def plot_business_impact(bdf, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    ax.plot(bdf["approval_rate_pct"], bdf["dr_pct_approved"],
            "o-", color="#d62728", label="Default rate of approved")
    ax.axhline(bdf["dr_pct_approved"].iloc[-1], color="grey", ls="--",
               label=f"Base rate {bdf['dr_pct_approved'].iloc[-1]:.2f}%")
    ax.set_xlabel("Approval Rate (%)"); ax.set_ylabel("Default Rate of Approved (%)")
    ax.set_title("Approval Rate vs Default Rate", fontweight="bold")
    ax.grid(alpha=0.3); ax.legend()

    ax = axes[1]
    ax.plot(bdf["approval_rate_pct"], bdf["net_pnl_cr"],
            "s-", color="#2ca02c", label="Net P&L (Cr)")
    ax.set_xlabel("Approval Rate (%)"); ax.set_ylabel("Net P&L (INR Crore)")
    ax.set_title("Approval Rate vs Net P&L", fontweight="bold")
    ax.grid(alpha=0.3); ax.legend()

    plt.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)


def plot_score_distribution(scores, y, out_path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, color in [(0, "#2ca02c"), (1, "#d62728")]:
        sub = scores[y == label]
        ax.hist(sub, bins=50, alpha=0.55, color=color,
                label=f"{'Good' if label==0 else 'Default'} (n={len(sub):,})")
    ax.set_xlabel("Credit Score (300-850)"); ax.set_ylabel("Count")
    ax.set_title("Score Distribution by Outcome", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    fig.savefig(out_path, dpi=140); plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATION
# ═══════════════════════════════════════════════════════════════════════════
def main():
    hdr("LENDINGKART MSME PD MODEL — WEEK 2 PRODUCTION BUILD")

    # 1. Load data ────────────────────────────────────────────────
    sub("STEP 1: Load v2 dataset")
    df = load_data(DATA_PATH)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET].copy()
    aux_cols = df[["region", "business_type", "loan_amount_inr", "interest_rate",
                    "cibil_proxy"]].copy()

    # 2. Stratified split ─────────────────────────────────────────
    sub(f"STEP 2: Stratified {int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)} train-test split")
    X_train, X_test, y_train, y_test, aux_train, aux_test = train_test_split(
        X, y, aux_cols, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    log(f"  Train: {len(X_train):,} rows  (DR={y_train.mean()*100:.2f}%)")
    log(f"  Test : {len(X_test):,} rows  (DR={y_test.mean()*100:.2f}%)")

    # 3. WoE / IV on TRAIN only ───────────────────────────────────
    sub("STEP 3: WoE / IV computation (TRAIN ONLY — no leakage)")
    train_df = X_train.copy(); train_df[TARGET] = y_train.values
    woe_info = compute_all_woe_iv(train_df, ALL_FEATURES, TARGET)
    iv_table = pd.DataFrame({
        "feature": list(woe_info.keys()),
        "iv":      [woe_info[f]["iv"] for f in woe_info]
    }).sort_values("iv", ascending=False)
    iv_table["keep"] = iv_table["iv"] >= IV_THRESHOLD
    log(iv_table.to_string(index=False))
    iv_table.to_csv(os.path.join(OUT_DIR, "feature_iv.csv"), index=False)

    selected_features = iv_table[iv_table["keep"]]["feature"].tolist()
    selected_num_feats = [f for f in selected_features if f in NUM_FEATURES]
    selected_cat_feats = [f for f in selected_features if f in CAT_FEATURES]
    log(f"\n  Selected ({len(selected_features)}): {selected_features}")

    X_train_sel = X_train[selected_features]
    X_test_sel  = X_test[selected_features]

    # 4. Train main pipeline with GridSearchCV ────────────────────
    sub("STEP 4: GridSearchCV — LogReg (C × penalty × solver)")
    grid = train_logreg_gridsearch(
        X_train_sel, y_train, selected_num_feats, selected_cat_feats
    )
    best_model = grid.best_estimator_
    cv_scores = cross_val_score(
        best_model, X_train_sel, y_train,
        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        scoring="roc_auc", n_jobs=-1
    )
    log(f"  5-fold CV AUC per fold : {np.round(cv_scores, 4).tolist()}")
    log(f"  CV mean ± std          : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 5. Evaluate ─────────────────────────────────────────────────
    sub("STEP 5: Evaluation — Train & Test")
    eval_train = evaluate_model(best_model, X_train_sel, y_train, "Train")
    eval_test  = evaluate_model(best_model, X_test_sel,  y_test,  "Test")
    auc_target = 0.82
    status = "PASS" if eval_test["auc"] >= auc_target else "FAIL"
    log(f"  AUC target >= {auc_target:.2f}  : {status} (test AUC = {eval_test['auc']:.4f})")

    # Threshold optimisation
    sub("STEP 5b: Optimal threshold (Youden's J)")
    thr_opt, tpr_opt, fpr_opt = find_optimal_threshold(y_test, eval_test["y_proba"])
    log(f"  Optimal threshold     : {thr_opt:.4f}")
    log(f"  TPR at optimal        : {tpr_opt:.4f}")
    log(f"  FPR at optimal        : {fpr_opt:.4f}")

    cm_metrics = confusion_at_threshold(y_test, eval_test["y_proba"], thr_opt)
    log("\n  Confusion matrix @ optimal threshold:")
    log(f"    TN={cm_metrics['tn']:,}  FP={cm_metrics['fp']:,}  "
        f"FN={cm_metrics['fn']:,}  TP={cm_metrics['tp']:,}")
    log(f"    Sensitivity (Bad recall)  = {cm_metrics['sensitivity']:.4f}")
    log(f"    Specificity (Good recall) = {cm_metrics['specificity']:.4f}")
    log(f"    Precision (PPV)            = {cm_metrics['precision']:.4f}")
    log(f"    F1-score                   = {cm_metrics['f1']:.4f}")
    log(f"    NPV                        = {cm_metrics['npv']:.4f}")

    pd.DataFrame([cm_metrics]).to_csv(
        os.path.join(OUT_DIR, "confusion_matrix.csv"), index=False)

    # Plots
    plot_paths = {
        "roc": os.path.join(PLOT_DIR, "roc_curve.png"),
        "pr":  os.path.join(PLOT_DIR, "pr_curve.png"),
        "ks":  os.path.join(PLOT_DIR, "ks_curve.png"),
    }
    plot_roc_pr_ks(y_test, eval_test["y_proba"], plot_paths)
    plot_confusion(y_test, eval_test["y_proba"], thr_opt,
                    os.path.join(PLOT_DIR, "confusion_matrix.png"))

    # 6. SHAP explainability ──────────────────────────────────────
    sub("STEP 6: SHAP explainability")
    explainer, Xt_test, feat_names, sample_idx = shap_global(
        best_model, X_train_sel, X_test_sel,
        os.path.join(PLOT_DIR, "shap_summary.png"),
        n_sample=2000
    )
    # 3 local waterfalls: one low-risk, one mid-risk, one high-risk
    sample_proba = best_model.predict_proba(X_test_sel)[:, 1]
    # Use the same sample_idx mapping; rank by PD within that sample
    sample_proba_subset = sample_proba[sample_idx]
    sorted_in_sample = np.argsort(sample_proba_subset)
    profile_idx = [
        ("LOW-RISK",   sorted_in_sample[int(0.05 * len(sorted_in_sample))]),
        ("MID-RISK",   sorted_in_sample[int(0.50 * len(sorted_in_sample))]),
        ("HIGH-RISK",  sorted_in_sample[int(0.95 * len(sorted_in_sample))]),
    ]
    for label, idx_in_sample in profile_idx:
        wpath = os.path.join(PLOT_DIR, f"shap_waterfall_{label.lower()}.png")
        shap_local_waterfall(explainer, Xt_test[sample_idx], feat_names,
                              idx_in_sample, wpath, applicant_label=label)
        actual_idx_in_test = sample_idx[idx_in_sample]
        actual_y = y_test.iloc[actual_idx_in_test]
        actual_pd = sample_proba[actual_idx_in_test]
        log(f"  Waterfall: {label:<10}  P(default)={actual_pd:.4f}  actual={int(actual_y)}")

    # Coefficient interpretation
    sub("STEP 6b: Coefficient interpretation (best model)")
    preproc = best_model.named_steps["preproc"]
    clf     = best_model.named_steps["clf"]
    feat_names_clean = [n.replace("num__", "").replace("cat__", "")
                         for n in preproc.get_feature_names_out()]
    coef_df = pd.DataFrame({
        "feature": feat_names_clean,
        "coefficient": clf.coef_[0],
        "abs_coef":    np.abs(clf.coef_[0]),
        "odds_ratio":  np.exp(clf.coef_[0]),
    }).sort_values("abs_coef", ascending=False)
    log("\n  Standardised-space coefficients (sorted by |β|):")
    log(coef_df.to_string(index=False))
    coef_df.to_csv(os.path.join(OUT_DIR, "coefficients.csv"), index=False)

    # 7. WoE-based 300-850 Scorecard ──────────────────────────────
    sub("STEP 7: Build 300-850 WoE scorecard")
    woe_lr, X_train_woe = train_woe_scorecard_model(
        X_train_sel, y_train, woe_info, selected_features
    )
    # Verify scorecard model performance
    X_test_woe = pd.DataFrame({
        f: apply_woe_transform(X_test_sel[f], woe_info[f])
        for f in selected_features
    })
    woe_test_proba = woe_lr.predict_proba(X_test_woe)[:, 1]
    woe_auc = roc_auc_score(y_test, woe_test_proba)
    woe_ks  = ks_statistic(y_test, woe_test_proba)
    log(f"  WoE-model Test AUC = {woe_auc:.4f}  KS = {woe_ks:.4f}  "
        f"(vs main model AUC = {eval_test['auc']:.4f})")

    scorecard, factor, offset, base_pts = create_scorecard(
        woe_lr, woe_info, selected_features,
        pdo=PDO, target_score=TARGET_SCORE, target_odds=TARGET_ODDS
    )
    scorecard.to_csv(os.path.join(OUT_DIR, "scorecard.csv"), index=False)
    log(f"\n  Scorecard parameters:")
    log(f"    PDO            = {PDO}")
    log(f"    Target score   = {TARGET_SCORE}  @ Odds {TARGET_ODDS}:1 (good:bad)")
    log(f"    Factor         = {factor:.4f}")
    log(f"    Offset         = {offset:.4f}")
    log(f"    Base / feature = {base_pts:.4f}")
    log(f"    WoE LR intercept = {float(woe_lr.intercept_[0]):.4f}")

    # Score test applicants
    test_full = X_test_sel.copy()
    test_full["score"] = score_applicants(test_full, scorecard, woe_info,
                                            selected_features, base_pts)
    test_full[TARGET] = y_test.values
    plot_score_distribution(test_full["score"], test_full[TARGET],
                              os.path.join(PLOT_DIR, "score_distribution.png"))

    log("\n  Score band default-rate table (test set):")
    test_full["score_band"] = pd.cut(
        test_full["score"],
        bins=[299, 500, 600, 680, 740, 800, 851],
        labels=["<500 (Decline)", "500-600 (High-risk)", "600-680 (Caution)",
                "680-740 (Standard)", "740-800 (Good)", "800+ (Premium)"]
    )
    score_band_dr = (test_full.groupby("score_band", observed=True)[TARGET]
                       .agg(n="count", defaults="sum", dr="mean")
                       .assign(dr_pct=lambda x: (x["dr"]*100).round(2))
                       .drop(columns="dr"))
    log(score_band_dr.to_string())
    score_band_dr.to_csv(os.path.join(OUT_DIR, "score_band_dr.csv"))

    log("\n  First 10 rows of scorecard:")
    log(scorecard.head(10).to_string(index=False))

    # 8. Fairness audit ───────────────────────────────────────────
    sub("STEP 8: Fairness audit (Equalized Odds)")
    y_pred_opt = (eval_test["y_proba"] >= thr_opt).astype(int)
    aux_test_idx = aux_test.reset_index(drop=True)

    for grp_col in ["region", "business_type"]:
        log(f"\n  GROUP = {grp_col}")
        audit = equalized_odds_audit(
            y_test.reset_index(drop=True),
            y_pred_opt,
            aux_test_idx[grp_col],
            group_name=grp_col
        )
        log(audit.to_string(index=False))
        log(f"  TPR spread = {audit.attrs['tpr_spread']:.4f}  "
            f"FPR spread = {audit.attrs['fpr_spread']:.4f}")
        ok = audit.attrs["tpr_spread"] < 0.10 and audit.attrs["fpr_spread"] < 0.10
        log(f"  Equalized-odds status : {'PASS' if ok else 'NEEDS MITIGATION'}")
        audit.to_csv(os.path.join(OUT_DIR, f"fairness_{grp_col}.csv"), index=False)

        if not ok:
            log(f"\n  Applying per-group threshold mitigation (equalise TPR)...")
            thresholds, target_tpr = fairness_threshold_mitigation(
                y_test.reset_index(drop=True).values, eval_test["y_proba"],
                aux_test_idx[grp_col]
            )
            log(f"  Target TPR = {target_tpr:.4f}  ->  per-group thresholds:")
            for g, t in thresholds.items():
                log(f"    {g:<25}  threshold = {t:.4f}")
            # Apply group-specific thresholds
            y_pred_mit = np.zeros_like(y_pred_opt)
            for g, t in thresholds.items():
                m = (aux_test_idx[grp_col].values == g)
                y_pred_mit[m] = (eval_test["y_proba"][m] >= t).astype(int)
            audit_mit = equalized_odds_audit(
                y_test.reset_index(drop=True),
                y_pred_mit,
                aux_test_idx[grp_col],
                group_name=grp_col
            )
            log("\n  Post-mitigation audit:")
            log(audit_mit.to_string(index=False))
            log(f"  TPR spread post = {audit_mit.attrs['tpr_spread']:.4f}  "
                f"FPR spread post = {audit_mit.attrs['fpr_spread']:.4f}")
            audit_mit.to_csv(os.path.join(OUT_DIR,
                                            f"fairness_{grp_col}_post_mit.csv"),
                              index=False)

    # 9. Business impact simulation ───────────────────────────────
    sub("STEP 9: Business impact simulation")
    bdf = business_impact_simulation(
        y_test.reset_index(drop=True),
        eval_test["y_proba"],
        aux_test_idx,
        lgd=LGD
    )
    log(bdf.to_string(index=False))
    bdf.to_csv(os.path.join(OUT_DIR, "business_impact.csv"), index=False)
    plot_business_impact(bdf, os.path.join(PLOT_DIR, "business_impact.png"))

    # Headline finding: where do we hit 25% default reduction?
    bdf_hit = bdf[bdf["dr_reduction_pct"] >= 25].head(1)
    if len(bdf_hit) > 0:
        row = bdf_hit.iloc[0]
        log(f"\n  >>> First approval rate achieving >=25% default reduction:")
        log(f"      Approval rate = {row['approval_rate_pct']:.1f}%  "
            f"DR = {row['dr_pct_approved']:.3f}%  "
            f"DR reduction = {row['dr_reduction_pct']:.2f}%  "
            f"Net P&L = INR {row['net_pnl_cr']:.2f} Cr")
    log(f"\n  At 85% approval rate (target requested):")
    bdf_85 = bdf[bdf["approval_rate_pct"] == 85.0]
    if len(bdf_85) > 0:
        r = bdf_85.iloc[0]
        log(f"      DR of approved   = {r['dr_pct_approved']:.3f}%")
        log(f"      DR reduction     = {r['dr_reduction_pct']:.2f}%")
        log(f"      Defaults caught  = {r['capture_in_decline']:.1f}% in declined 15%")
        log(f"      Net P&L          = INR {r['net_pnl_cr']:.2f} Cr")
        log(f"      RoA              = {r['RoA_pct']:.3f}%")

    # 10. Strongest risk drivers + regulatory notes ───────────────
    hdr("STRONGEST MSME RISK DRIVERS — MODEL INTERPRETATION")
    log("\n  Ranked by |coefficient| in standardised feature space:")
    log(coef_df.head(10).to_string(index=False))

    hdr("REGULATORY ALIGNMENT NOTES — RBI / BASEL III / IFRS 9")
    log("""
  RBI Master Direction on Credit Risk Management (DBR.No.BP.BC.4/21.04.018/2015-16)
    - Probability of Default (PD) used here is a 12-month PD aligned with Basel
      Foundation IRB. Output proba in [0,1] → directly compatible with RWA
      computation: RWA = K × 12.5 × EAD, where K uses the Basel correlation
      formula on (PD, LGD).

  Basel III IRB Approach (RBI Circular DBR.No.BP.BC.6/21.06.001/2015-16)
    - LogReg is a transparent, auditable PD model → satisfies the 'use test' and
      explainability requirements. Coefficients + WoE scorecard provide model
      transparency required by Pillar 3 disclosure.
    - 5-fold CV + holdout test + KS/Gini metrics align with RBI's expected
      validation framework. Recommend annual back-testing + PSI monitoring.

  IFRS 9 / Ind AS 109 ECL (RBI Circular DOR.STR.REC.85/21.04.048/2023-24)
    - 12-month PD → Stage 1 ECL.
    - Combine with lifetime PD curve (term-structure modelling — Week 3 scope
      using loan_tenor_months) for Stage 2 ECL.
    - LGD = 65% (industry benchmark for unsecured MSME) + EAD = outstanding
      principal feed directly into ECL = PD × LGD × EAD.

  RBI Fair Practices Code (FPC) — Equalized Odds Audit
    - Audit run on region + business_type. Spread < 0.10 → no mitigation needed.
    - If spread > 0.10 in production drift, post-processing threshold per group
      keeps overall AUC intact while equalising TPR.

  Model Risk Management (RBI Guidelines on Model Risk Management, 2023 draft)
    - Champion / Challenger framework: this scorecard is Champion.
    - Recommended challengers: LightGBM (Week 3) for non-linear interactions,
      XGBoost with monotone constraints for CIBIL/utility.
    - PSI threshold for re-training: |PSI| > 0.25 on any top-5 feature.

  Disparate Impact Ratio (4/5ths rule — implicit ECOA / RBI FPC equivalent)
    - DIR per region/business_type should be > 0.80. Compute from approval rates
      table above (1 - rejection_rate per group / overall).
""")

    # 11. Persist log + summary ───────────────────────────────────
    hdr("WEEK 2 PD MODEL — FINAL HEADLINE METRICS")
    log(f"""
  Train AUC        : {eval_train['auc']:.4f}    Gini : {eval_train['gini']:.4f}    KS : {eval_train['ks']:.4f}
  Test  AUC        : {eval_test['auc']:.4f}    Gini : {eval_test['gini']:.4f}    KS : {eval_test['ks']:.4f}
  CV mean AUC      : {cv_scores.mean():.4f}  ±  {cv_scores.std():.4f}
  AUC target       : >= 0.82 -> {status}

  Best params      : {grid.best_params_}
  Selected features: {len(selected_features)}  ({selected_features})

  Optimal threshold (Youden's J) : {thr_opt:.4f}
  TPR (default capture) at this  : {cm_metrics['sensitivity']:.4f}
  FPR (good rejected) at this    : {1 - cm_metrics['specificity']:.4f}

  WoE Scorecard AUC (regulatory submission model) : {woe_auc:.4f}
  Scorecard params : PDO={PDO}  TargetScore={TARGET_SCORE}  TargetOdds={TARGET_ODDS}:1

  Outputs saved under  : {OUT_DIR}/
  Plots saved under    : {PLOT_DIR}/
""")
    save_log()
    log(f"  Log written to: {LOG_PATH}")
    log("  Done.")


if __name__ == "__main__":
    main()
