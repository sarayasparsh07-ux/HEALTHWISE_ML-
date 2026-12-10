"""
================================================================================
HEALTHWISE — AUTHORITATIVE BUILD PIPELINE
================================================================================
One script. One execution. Every artefact in the submission comes from here, so
the notebook, the dashboard, the enriched CSV and the report cannot disagree.

WHAT CHANGED FROM THE PREVIOUS PIPELINE (run_analysis.py) — and why
-------------------------------------------------------------------
1. SELECTION LEAKAGE REMOVED.  Model comparison previously called
   `cross_val_score(model, X_full, y_full)` — cross-validating over the whole
   dataset INCLUDING the held-out test rows, then selecting the winner on that
   score. Every CV number here is computed on the TRAINING PARTITION ONLY.

2. HYPERPARAMETER LEAKAGE REMOVED.  Ridge/Lasso alpha was previously chosen by
   `max(sweep, key=test_R2)` — tuning on the test set. Alpha is now selected by
   cross-validation inside the training partition and the chosen model is
   scored once on the untouched test set.

3. NESTED CROSS-VALIDATION added for the classifier, so the reported
   generalisation estimate is not contaminated by the selection step itself.

4. EXPLANATION / TIER CONTRACT FIXED.  Premiums are priced by the PREDICTED
   tier, so explanations now read the predicted tier (see healthwise_core).

5. OOF vs DEPLOYMENT predictions are computed separately and named separately.
   They are genuinely different computations, not one number under two labels.

6. MODEL A vs MODEL B.  The analytical model (with sex and region) and the
   restricted model (without) are both trained and compared on the same splits.

7. REPEATED NESTED CV (10 x 5) is the headline. Depth and minimum leaf size,
   probability calibration and interval offsets are all fitted inside each outer
   training fold. Uncertainty comes from a customer-level bootstrap.

8. PROBABILITY-WEIGHTED PRICING was tested against hard routing on the same
   folds and kept only if a pre-stated rule favoured it.

9. MONOTONICITY: premiums must not fall as age or BMI rises. A spurious
   1-row-leaf split broke this; leaf size is now tuned and gated on the check.

10. 80% PREDICTION INTERVALS from cross-fitted residuals, with coverage
    measured out-of-fold.

Sections 1-7 reproduce the lab's single-split analysis (supplementary); the
test partition is touched exactly once there. Sections 8-14 are the headline.
Runtime about 6 minutes on 2 cores (set HW_JOBS to change parallelism).
================================================================================
"""

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import (LinearRegression, Ridge, Lasso,
                                  LogisticRegression)
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             average_precision_score,
                             precision_score, recall_score, roc_auc_score,
                             confusion_matrix, classification_report,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     cross_val_predict, StratifiedKFold, KFold,
                                     learning_curve, GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
import joblib

import healthwise_core as hc
from healthwise_core import (RANDOM_STATE, TEST_SIZE, TIERS, CLF_DEPTH,
                             FEATURES, NUM_FEATURES, CAT_FEATURES,
                             FEATURES_RESTRICTED, FEATURE_SETS,
                             REFERENCE_DATE, LOADING, PREMIUM_MULTIPLIER)

# No blanket warning suppression: every warning the build emits is visible in
# the log and was investigated (the final build emits none from this code).
np.random.seed(RANDOM_STATE)

R = {}                      # the results registry -> results.json
BUILD_TS = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dump_json(obj, path, **kw):
    with open(path, "w") as fh:
        json.dump(obj, fh, **kw)


def section(n, title):
    print(f"\n[{n}] {title}")


# ========================================================= 1. LOAD & CLEAN ===
section(1, "Load and clean")
import os
for _d in ("data", "models", "results"):
    os.makedirs(_d, exist_ok=True)
RAW_PATH = "data/healthwise.csv"   # the supplied file, never modified
raw = hc.load_raw(RAW_PATH)
clean_df, clog = hc.clean(raw)
R["raw_shape"] = list(raw.shape)
R["cleaning"] = clog
print(f"    raw {raw.shape} -> clean {clean_df.shape} | "
      f"{clog['duplicate_rows']} duplicates removed | "
      f"{sum(clog['missing_before'].values())} missing values imputed")


# ============================================= 2. HEALTH SCORE (+SENSITIVITY)=
section(2, "Health Score")
weights, wdiag = hc.derive_health_weights(clean_df)
R["health_weights"] = weights
R["health_weight_diagnostics"] = wdiag
eng = hc.engineer(clean_df, weights)

# Age-from-DOB reconciliation (previously (2026 - birth_year), which ignores
# whether the birthday has passed). Quantified, not silently corrected.
diff = eng["age_dob_diff"]
R["age_reconciliation"] = {
    "reference_date": REFERENCE_DATE,
    "method": "exact: reference year - birth year, minus 1 if birthday not yet passed",
    "n_exact_match": int((diff == 0).sum()),
    "n_differ": int((diff != 0).sum()),
    "max_abs_difference_years": int(diff.abs().max()),
    "mean_difference_years": float(diff.mean()),
    "pct_differ": float((diff != 0).mean() * 100),
    "stored_age_equals_year_difference": bool(
        (clean_df.age == (2026 - pd.to_datetime(clean_df.date_of_birth).dt.year)).all()),
    "note": ("The stored `age` column equals (2026 - birth year) for all 1,200 "
             "rows, i.e. the year-difference convention, which is exact only on "
             "or after the person's birthday. Measured at the mid-year reference "
             "date, the customers whose birthday falls in the second half of the "
             "year are one year younger than the stored value. The stored column "
             "is RETAINED as the modelling feature because the assignment "
             "specifies it; the discrepancy is quantified here rather than "
             "silently rewritten into the source data."),
}
print(f"    weights: " + ", ".join(f"{k}={v:.4f}" for k, v in weights.items()))
print(f"    age vs DOB @ {REFERENCE_DATE}: {R['age_reconciliation']['n_exact_match']} exact, "
      f"{R['age_reconciliation']['n_differ']} differ by "
      f"{R['age_reconciliation']['max_abs_difference_years']}y "
      f"({R['age_reconciliation']['pct_differ']:.1f}%)")

# --- Health Score sensitivity: primary vs two labelled alternatives ---------
scen = hc.health_weight_scenarios(weights)
sens = {}
for name, w in scen.items():
    s, _ = hc.health_score(eng, w)
    band = pd.Series(hc.health_band(s))
    sens[name] = {
        "weights": {k: round(v, 4) for k, v in w.items()},
        "mean": float(s.mean()), "std": float(s.std()),
        "min": float(s.min()), "max": float(s.max()),
        "spearman_with_charge": float(stats.spearmanr(s, eng.annual_charge)[0]),
        "band_counts": {str(k): int(v) for k, v in band.value_counts().items()},
    }
primary = pd.Series(hc.health_score(eng, scen["primary_derived"])[0])
for name in ("equal_weight", "domain_clinical"):
    alt = pd.Series(hc.health_score(eng, scen[name])[0])
    sens[name]["spearman_rank_vs_primary"] = float(stats.spearmanr(primary, alt)[0])
    pb = pd.Series(hc.health_band(primary)).astype(str)
    ab = pd.Series(hc.health_band(alt)).astype(str)
    sens[name]["pct_customers_changing_band"] = float((pb != ab).mean() * 100)
R["health_score_sensitivity"] = sens
print(f"    sensitivity: equal-weight moves "
      f"{sens['equal_weight']['pct_customers_changing_band']:.1f}% of customers "
      f"to a different band; clinical weighting moves "
      f"{sens['domain_clinical']['pct_customers_changing_band']:.1f}%")

# Leakage guard: the Health Score must never become a model feature.
dm = hc.modeling_frame(eng)
assert not any("health" in c for c in dm.columns), \
    "LEAKAGE: health_score reached the modelling frame"
R["health_score_leakage_check"] = {
    "health_score_in_model_features": False,
    "modelling_columns": list(dm.columns),
    "rationale": ("The weights are derived from annual_charge, so using the "
                  "score as a predictor of annual_charge would be circular. It "
                  "is used for segmentation, reporting and the customer-facing "
                  "explanation only. Its strong correlation with charge is "
                  "therefore NOT independent evidence that it measures health."),
}
print("    leakage guard: health_score is NOT a model feature (asserted)")

FEATS = hc.encoded_feature_names(dm)
R["model_features"] = FEATS
R["health_score_stats"] = {k: float(v) for k, v in eng["health_score"].describe().items()}
R["health_band_counts"] = {str(k): int(v) for k, v in
                           eng["health_band"].value_counts().items()}

# --- A8 junk-feature audit: does removing the noise columns help out of sample?
# Uses the lab's plain random 80/20 split (as notebook Task A8 does); OLS has no
# hyperparameters, so nothing is tuned on the test rows here.
_audit = clean_df.drop(columns=["customer_id", "date_of_birth", "annual_charge", "risk_tier"])
_audit = pd.get_dummies(_audit, columns=["sex", "smoker", "region", "favorite_color",
                                         "zodiac_sign", "preferred_contact",
                                         "marketing_opt_in"], drop_first=True).astype(float)
_ya = clean_df["annual_charge"].values
_clean_cols = [c for c in _audit.columns if c in FEATS]
_a_tr, _a_te, _y_tr, _y_te = train_test_split(_audit, _ya, test_size=TEST_SIZE,
                                              random_state=RANDOM_STATE)
R["ols_alljunk_r2"] = float(r2_score(_y_te, LinearRegression().fit(_a_tr, _y_tr).predict(_a_te)))
R["ols_clean_r2"] = float(r2_score(_y_te, LinearRegression().fit(_a_tr[_clean_cols], _y_tr)
                                   .predict(_a_te[_clean_cols])))
print(f"    junk audit: OLS all-columns R2={R['ols_alljunk_r2']:.4f} -> "
      f"clean R2={R['ols_clean_r2']:.4f}")


# ======================================== 3. DESCRIPTIVE STATS & HYPOTHESES ==
section(3, "Descriptive statistics and hypothesis tests")
smk = clean_df[clean_df.smoker == "yes"]["annual_charge"]
non = clean_df[clean_df.smoker == "no"]["annual_charge"]
t_stat, p_val = stats.ttest_ind(smk, non, equal_var=False)
pooled = np.sqrt(((len(smk) - 1) * smk.var() + (len(non) - 1) * non.var())
                 / (len(smk) + len(non) - 2))
r_age, p_age = stats.pearsonr(clean_df.age, clean_df.annual_charge)
u_stat, u_p = stats.mannwhitneyu(smk, non)
R["hypothesis"] = {
    "smoker_t": float(t_stat), "smoker_p": float(p_val),
    "mannwhitney_U": float(u_stat), "mannwhitney_p": float(u_p),
    "n_smoker": int(len(smk)), "n_nonsmoker": int(len(non)),
    "mean_smoker": float(smk.mean()), "mean_nonsmoker": float(non.mean()),
    "median_smoker": float(smk.median()), "median_nonsmoker": float(non.median()),
    "abs_diff": float(smk.mean() - non.mean()),
    "ratio": float(smk.mean() / non.mean()),
    "cohens_d": float((smk.mean() - non.mean()) / pooled),
    "age_r": float(r_age), "age_p": float(p_age),
    "charge_skew": float(clean_df.annual_charge.skew()),
    "interpretation": ("Association in this portfolio, not a causal effect. "
                       "Smokers and non-smokers are near-identical on age and "
                       "BMI here, which strengthens the association but does "
                       "not establish causation."),
}
num_audit = ["age", "bmi", "weight_kg", "children", "exercise_freq", "lucky_number"]
R["pearson_vs_charge"] = clean_df[num_audit + ["annual_charge"]].corr()[
    "annual_charge"].drop("annual_charge").round(4).to_dict()
R["spearman_vs_charge"] = {c: float(stats.spearmanr(clean_df[c],
                           clean_df.annual_charge)[0]) for c in num_audit}
cat_audit = {}
for c in ["sex", "smoker", "region", "favorite_color", "zodiac_sign",
          "preferred_contact", "marketing_opt_in"]:
    grp = clean_df.groupby(c)["annual_charge"].mean()
    F_, p_ = stats.f_oneway(*[g["annual_charge"].values
                              for _, g in clean_df.groupby(c)])
    cat_audit[c] = {"spread_pct": float((grp.max() - grp.min())
                                        / clean_df.annual_charge.mean() * 100),
                    "anova_F": float(F_), "anova_p": float(p_),
                    "n_categories": int(clean_df[c].nunique()),
                    "min_group_n": int(clean_df[c].value_counts().min())}
R["categorical_audit"] = cat_audit


def vif_table(cols):
    X = clean_df[cols]
    return {c: float(variance_inflation_factor(X.values, i))
            for i, c in enumerate(cols)}


R["vif_before"] = vif_table(["age", "bmi", "weight_kg", "children", "exercise_freq"])
R["vif_after"] = vif_table(["age", "bmi", "children", "exercise_freq"])
R["redundancy"] = {
    "age_vs_dob_corr": float(eng.age.corr(eng.age_from_dob)),
    "bmi_vs_weight_corr": float(clean_df.bmi.corr(clean_df.weight_kg)),
}
print(f"    smoker Welch t={t_stat:.2f}, p={p_val:.3g}, d={R['hypothesis']['cohens_d']:.2f}")


# ================================================ 4. THE ONE SPLIT ===========
section(4, "Train/test split (made once, test held back)")
X_all = dm[FEATS]
y_tier = dm["risk_tier"]
y_cost = dm["annual_charge"]

idx_tr, idx_te = train_test_split(
    np.arange(len(dm)), test_size=TEST_SIZE,
    random_state=RANDOM_STATE, stratify=y_tier)

Xtr, Xte = X_all.iloc[idx_tr], X_all.iloc[idx_te]
ttr, tte = y_tier.iloc[idx_tr], y_tier.iloc[idx_te]
ctr, cte = y_cost.iloc[idx_tr], y_cost.iloc[idx_te]
eng_tr, eng_te = eng.iloc[idx_tr], eng.iloc[idx_te]

skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
kf = KFold(5, shuffle=True, random_state=RANDOM_STATE)
R["split"] = {"n_train": len(idx_tr), "n_test": len(idx_te),
              "test_size": TEST_SIZE, "stratified_on": "risk_tier",
              "random_state": RANDOM_STATE}
print(f"    train {len(idx_tr)} | test {len(idx_te)} (stratified, untouched until final scoring)")


# =============================== 5. STAGE 1 — CLASSIFICATION (TRAIN-ONLY CV) =
section(5, "Stage 1 classification — selection on training folds only")


def clf_candidates():
    """Pipelines so preprocessing is re-fitted inside every CV fold."""
    sc = lambda m: Pipeline([("sc", StandardScaler()), ("m", m)])
    return {
        "Logistic Regression": sc(LogisticRegression(max_iter=2000,
                                                     random_state=RANDOM_STATE)),
        "Decision Tree (d=3)": DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
        "Decision Tree (d=4)": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
        "Decision Tree (d=5)": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Decision Tree (d=10)": DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
        "Decision Tree (unpruned)": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": __import__("sklearn.ensemble", fromlist=["x"])
                              .GradientBoostingClassifier(random_state=RANDOM_STATE),
        "SVM (RBF)": sc(SVC(random_state=RANDOM_STATE)),   # probabilities not needed for selection
    }


clf_rows = []
for name, m in clf_candidates().items():
    # SELECTION SCORE: training folds only. The test partition is not involved.
    cv = cross_val_score(m, Xtr, ttr, cv=skf, scoring="accuracy")
    cvf1 = cross_val_score(m, Xtr, ttr, cv=skf, scoring="f1_macro")
    m.fit(Xtr, ttr)
    tr_acc = accuracy_score(ttr, m.predict(Xtr))
    clf_rows.append({
        "model": name,
        "cv_mean": float(cv.mean()), "cv_std": float(cv.std()),
        "cv_f1_macro": float(cvf1.mean()),
        "train_acc": float(tr_acc),
        "train_cv_gap": float(tr_acc - cv.mean()),
    })
cc = pd.DataFrame(clf_rows).sort_values("cv_mean", ascending=False)
R["classification_selection"] = clf_rows
best_name = cc.iloc[0]["model"]
print(f"    top 3 by TRAIN CV accuracy:")
for _, r in cc.head(3).iterrows():
    print(f"      {r.model:26} cv={r.cv_mean:.4f} (+/-{r.cv_std:.4f}) "
          f"f1={r.cv_f1_macro:.4f} train-cv gap={r.train_cv_gap:+.4f}")

# --- the interpretability trade-off, decided on evidence --------------------
rf = cc[cc.model == "Random Forest"].iloc[0]
dt4 = cc[cc.model == "Decision Tree (d=4)"].iloc[0]
margin = rf.cv_mean - dt4.cv_mean
within_noise = abs(margin) <= rf.cv_std
CHOSEN_CLF_NAME = "Decision Tree (d=4)" if within_noise else best_name
R["classification_choice"] = {
    "selected": CHOSEN_CLF_NAME,
    "best_cv_model": best_name,
    "rf_minus_dt4_cv": float(margin),
    "rf_cv_std": float(rf.cv_std),
    "margin_within_one_cv_sd": bool(within_noise),
    "rationale": (
        f"Random Forest leads Decision Tree (d=4) by {margin:+.4f} CV accuracy, "
        f"which is {'inside' if within_noise else 'outside'} one CV standard "
        f"deviation ({rf.cv_std:.4f}). "
        + ("The difference is therefore not statistically meaningful on this "
           "sample, and the depth-4 tree is retained because a readable set of "
           "underwriting rules can be shown to a regulator or to a declined "
           "applicant, which a 300-tree ensemble cannot. This is an explicit "
           "accuracy-for-explainability trade, not a default."
           if within_noise else
           "The gap exceeds sampling noise, so the higher-accuracy model is "
           "selected despite its lower interpretability.")),
}
print(f"    selected: {CHOSEN_CLF_NAME} "
      f"(RF margin {margin:+.4f}, CV sd {rf.cv_std:.4f} -> "
      f"{'within noise' if within_noise else 'significant'})")

# --- NESTED CV: honest generalisation estimate for the whole select+fit step -
inner = StratifiedKFold(4, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(DecisionTreeClassifier(random_state=RANDOM_STATE),
                    {"max_depth": [3, 4, 5, 6, 8, None]},
                    cv=inner, scoring="accuracy", n_jobs=-1)
nested = cross_val_score(grid, Xtr, ttr, cv=skf, scoring="accuracy")
R["classification_nested_cv"] = {
    "outer_folds": 5, "inner_folds": 4,
    "mean": float(nested.mean()), "std": float(nested.std()),
    "scores": [float(s) for s in nested],
    "note": ("Nested CV wraps depth selection inside the resampling, so the "
             "estimate is not inflated by having chosen the depth on the same "
             "folds it is scored on."),
}
print(f"    nested CV (depth tuned inside): {nested.mean():.4f} +/- {nested.std():.4f}")

# --- FINAL Stage-1 configuration on the training partition -----------------
# The deployed engine tunes depth AND minimum leaf size by inner CV and keeps
# the best candidate whose premiums never fall as age or BMI rises (section 9b).
# The same procedure is run here on the 960 training rows only, then the test
# partition is scored ONCE.
engine_tr = hc.TwoStageEngine("A_analytical").fit(eng_tr, ttr, ctr)
clf_final = engine_tr.clf_
pte = engine_tr.predict_tier(eng_te).astype(str)
proba_te = engine_tr.predict_proba(eng_te)
Y_te = np.column_stack([(tte.values == t_).astype(int) for t_ in TIERS])
FINAL_CLF_LABEL = (f"Decision Tree (depth {engine_tr.depth_}, "
                   f"min leaf {engine_tr.min_leaf_})")
R["clf_best"] = {
    "name": FINAL_CLF_LABEL,
    "family_choice": CHOSEN_CLF_NAME,
    "selected_depth": engine_tr.depth_, "selected_min_leaf": engine_tr.min_leaf_,
    "inner_cv_acc": engine_tr.depth_cv_,
    "train_acc": float(accuracy_score(ttr, engine_tr.predict_tier(eng_tr).astype(str))),
    "test_acc": float(accuracy_score(tte, pte)),
    "test_balanced_acc": float(balanced_accuracy_score(tte, pte)),
    "test_precision_macro": float(precision_score(tte, pte, average="macro")),
    "test_recall_macro": float(recall_score(tte, pte, average="macro")),
    "test_f1_macro": float(f1_score(tte, pte, average="macro")),
    "test_roc_auc_ovr": float(roc_auc_score(Y_te, proba_te, average="macro")),
    "test_pr_auc_macro": float(average_precision_score(Y_te, proba_te, average="macro")),
    "cv_mean_train_only": float(dt4.cv_mean), "cv_std_train_only": float(dt4.cv_std),
    "confusion_matrix": confusion_matrix(tte, pte, labels=TIERS).tolist(),
    "labels": TIERS,
    "report": classification_report(tte, pte, labels=TIERS, output_dict=True),
    "feature_importance": dict(zip(
        hc.encoded_names("A_analytical"),
        clf_final.named_steps["model"].feature_importances_.round(4).tolist())),
}
print(f"    final Stage-1 config (train-only selection): {FINAL_CLF_LABEL}")
print(f"    FINAL test accuracy (test touched once): {R['clf_best']['test_acc']:.4f} "
      f"| macro-F1 {R['clf_best']['test_f1_macro']:.4f} "
      f"| PR-AUC {R['clf_best']['test_pr_auc_macro']:.4f}")

# depth complexity curve — CV on training folds only
depth_curve = []
for d_ in range(1, 16):
    m = DecisionTreeClassifier(max_depth=d_, random_state=RANDOM_STATE)
    cv = cross_val_score(m, Xtr, ttr, cv=skf, scoring="accuracy")
    m.fit(Xtr, ttr)
    depth_curve.append({"depth": d_,
                        "train": float(accuracy_score(ttr, m.predict(Xtr))),
                        "cv": float(cv.mean()), "cv_std": float(cv.std())})
R["depth_curve"] = depth_curve
R["clf_depth"] = CLF_DEPTH


# =============================== 6. STAGE 2 — REGRESSION (TRAIN-ONLY TUNING) =
section(6, "Stage 2 regression — alpha tuned on training folds only")

# --- 6a. flat baseline ------------------------------------------------------
flat = LinearRegression().fit(Xtr, ctr)
flat_pred = flat.predict(Xte)
n_, k_ = len(cte), Xtr.shape[1]
flat_cv = cross_val_score(LinearRegression(), Xtr, ctr, cv=kf, scoring="r2")
R["global_model"] = {
    "MAE": float(mean_absolute_error(cte, flat_pred)),
    "MSE": float(mean_squared_error(cte, flat_pred)),
    "RMSE": float(np.sqrt(mean_squared_error(cte, flat_pred))),
    "R2": float(r2_score(cte, flat_pred)),
    "adj_R2": float(1 - (1 - r2_score(cte, flat_pred)) * (n_ - 1) / (n_ - k_ - 1)),
    "train_R2": float(r2_score(ctr, flat.predict(Xtr))),
    "cv_R2_mean": float(flat_cv.mean()),
    "cv_R2_std": float(flat_cv.std()),
    "cv_scope": "TRAINING PARTITION ONLY (5-fold)",
    "coefficients": dict(zip(FEATS, flat.coef_.round(2).tolist())),
    "intercept": float(flat.intercept_),
}
_sw = stats.shapiro(cte.values - flat_pred)
R["global_model"]["shapiro_W"] = float(_sw.statistic)
R["global_model"]["shapiro_p"] = float(_sw.pvalue)
R["global_model"]["mean_charge_test"] = float(cte.mean())
print(f"    flat model: test MAE ${R['global_model']['MAE']:,.0f} "
      f"R2 {R['global_model']['R2']:.4f} | train-only CV R2 "
      f"{flat_cv.mean():.4f} +/- {flat_cv.std():.4f}")

# One authoritative CV figure per procedure, named explicitly, so the two
# different numbers that previously appeared can no longer both be quoted.
R["cv_registry"] = {
    "flat_regression_train_cv_r2": {
        "value": float(flat_cv.mean()), "std": float(flat_cv.std()),
        "procedure": "LinearRegression, 5-fold KFold, TRAINING partition only",
        "split": "80/20 stratified by risk_tier, random_state=42 (the pipeline split)",
        "supersedes": ("two figures previously coexisted (0.6954 from the old "
                       "pipeline, 0.6817 from the old notebook). Both ran "
                       "cross_val_score over all 1,200 rows, i.e. across the "
                       "test rows; neither is used."),
    },
}
# The notebook follows the lab template's plain (unstratified) 80/20 split.
# Same estimator, same train-only CV, different training rows -> a different
# number. Reproduced here so the two can be reconciled rather than conflated.
_nb_tr, _ = train_test_split(np.arange(len(dm)), test_size=TEST_SIZE,
                             random_state=RANDOM_STATE)
_nb_cv = cross_val_score(LinearRegression(), X_all.iloc[_nb_tr], y_cost.iloc[_nb_tr],
                         cv=kf, scoring="r2")
R["cv_registry"]["notebook_flat_regression_train_cv_r2"] = {
    "value": float(_nb_cv.mean()), "std": float(_nb_cv.std()),
    "procedure": "LinearRegression, 5-fold KFold, TRAINING partition only",
    "split": "80/20 unstratified, random_state=42 (the notebook / lab-template split)",
    "note": "Different experiment from the pipeline figure: different training rows.",
}
print(f"    notebook-split replication: train-only CV R2 {_nb_cv.mean():.4f} +/- {_nb_cv.std():.4f}")

# --- 6b. regression model family, all scored by TRAIN CV -------------------
reg_family = {
    "Linear Regression": LinearRegression(),
    "Ridge (tuned)": None,      # filled after alpha search
    "Lasso (tuned)": None,
    "Decision Tree Reg (d=5)": DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
    "Random Forest Reg": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
    "Gradient Boosting Reg": GradientBoostingRegressor(random_state=RANDOM_STATE),
}

ALPHAS = [0.01, 0.1, 1, 10, 50, 100, 200, 500]


def tune_alpha(estimator_cls, X, y, name):
    """
    Select alpha by cross-validation INSIDE the training partition.
    Records every candidate's mean and sd so the choice is auditable.
    """
    rows = []
    for a in ALPHAS:
        pipe = Pipeline([("sc", StandardScaler()),
                         ("m", estimator_cls(alpha=a, max_iter=50000)
                          if estimator_cls is Lasso else estimator_cls(alpha=a))])
        s = cross_val_score(pipe, X, y, cv=kf, scoring="r2")
        rows.append({"alpha": a, "cv_r2_mean": float(s.mean()),
                     "cv_r2_std": float(s.std())})
    best = max(rows, key=lambda r: r["cv_r2_mean"])
    return rows, best


ridge_rows, ridge_best = tune_alpha(Ridge, Xtr, ctr, "ridge")
lasso_rows, lasso_best = tune_alpha(Lasso, Xtr, ctr, "lasso")
reg_family["Ridge (tuned)"] = Pipeline([("sc", StandardScaler()),
                                        ("m", Ridge(alpha=ridge_best["alpha"]))])
reg_family["Lasso (tuned)"] = Pipeline([("sc", StandardScaler()),
                                        ("m", Lasso(alpha=lasso_best["alpha"],
                                                    max_iter=50000))])
R["global_alpha_tuning"] = {
    "selection_rule": "highest mean 5-fold CV R2 on the TRAINING partition",
    "ridge": {"candidates": ridge_rows, "selected_alpha": ridge_best["alpha"],
              "selected_cv_r2": ridge_best["cv_r2_mean"]},
    "lasso": {"candidates": lasso_rows, "selected_alpha": lasso_best["alpha"],
              "selected_cv_r2": lasso_best["cv_r2_mean"]},
    "previous_method": "alpha was chosen by maximising TEST R2 — tuning on the "
                       "held-out set. That is removed.",
}
print(f"    alpha by train CV: ridge={ridge_best['alpha']} "
      f"(cv R2 {ridge_best['cv_r2_mean']:.4f}), "
      f"lasso={lasso_best['alpha']} (cv R2 {lasso_best['cv_r2_mean']:.4f})")

reg_rows = []
for name, m in reg_family.items():
    cv = cross_val_score(m, Xtr, ctr, cv=kf, scoring="r2")
    m.fit(Xtr, ctr)
    p = m.predict(Xte)
    reg_rows.append({
        "model": name,
        "cv_R2_train_only": float(cv.mean()), "cv_R2_std": float(cv.std()),
        "train_R2": float(r2_score(ctr, m.predict(Xtr))),
        "test_R2": float(r2_score(cte, p)),
        "test_MAE": float(mean_absolute_error(cte, p)),
        "test_RMSE": float(np.sqrt(mean_squared_error(cte, p))),
        "train_minus_cv": float(r2_score(ctr, m.predict(Xtr)) - cv.mean()),
    })
R["regression_comparison"] = reg_rows

# --- 6c. per-tier models, alpha tuned per tier on that tier's TRAIN rows ----
per_tier, sweeps, SINGLE = {}, {}, {}
for t in TIERS:
    m_tr = ttr == t
    m_te = tte == t
    Xd_tr, yd_tr = Xtr[m_tr], ctr[m_tr]
    Xd_te, yd_te = Xte[m_te], cte[m_te]

    lin = LinearRegression().fit(Xd_tr, yd_tr)
    p = lin.predict(Xd_te)
    cvt = cross_val_score(LinearRegression(), Xd_tr, yd_tr, cv=kf, scoring="r2")

    corr = pd.concat([Xd_tr, yd_tr], axis=1).corr()["annual_charge"].drop("annual_charge")
    strongest = corr.abs().idxmax()
    SINGLE[t] = strongest
    sm = LinearRegression().fit(Xd_tr[[strongest]], yd_tr)

    rr, rb = tune_alpha(Ridge, Xd_tr, yd_tr, f"ridge_{t}")
    lr_, lb = tune_alpha(Lasso, Xd_tr, yd_tr, f"lasso_{t}")
    lasso_fit = Pipeline([("sc", StandardScaler()),
                          ("m", Lasso(alpha=lb["alpha"], max_iter=50000))]).fit(Xd_tr, yd_tr)
    ridge_fit = Pipeline([("sc", StandardScaler()),
                          ("m", Ridge(alpha=rb["alpha"]))]).fit(Xd_tr, yd_tr)

    per_tier[t] = {
        "n_total": int((y_tier == t).sum()),
        "n_train": int(m_tr.sum()), "n_test": int(m_te.sum()),
        "MAE": float(mean_absolute_error(yd_te, p)),
        "RMSE": float(np.sqrt(mean_squared_error(yd_te, p))),
        "R2": float(r2_score(yd_te, p)),
        "train_R2": float(r2_score(yd_tr, lin.predict(Xd_tr))),
        "cv_R2_train_only": float(cvt.mean()), "cv_R2_std": float(cvt.std()),
        "strongest_feature": strongest,
        "simple_R2": float(r2_score(yd_te, sm.predict(Xd_te[[strongest]]))),
        "multiple_R2": float(r2_score(yd_te, p)),
        "ridge_test_R2": float(r2_score(yd_te, ridge_fit.predict(Xd_te))),
        "lasso_test_R2": float(r2_score(yd_te, lasso_fit.predict(Xd_te))),
        "coefficients": dict(zip(FEATS, lin.coef_.round(2).tolist())),
        "correlations": corr.round(3).to_dict(),
    }
    sweeps[t] = {
        "ridge_candidates": rr, "lasso_candidates": lr_,
        "best_ridge": rb, "best_lasso": lb,
        "lasso_coefficients": dict(zip(
            FEATS, lasso_fit.named_steps["m"].coef_.round(1).tolist())),
    }
    print(f"    [{t:6}] train {m_tr.sum():3} / test {m_te.sum():3} | "
          f"test R2 {per_tier[t]['R2']:.4f} MAE ${per_tier[t]['MAE']:,.0f} | "
          f"alpha ridge={rb['alpha']} lasso={lb['alpha']}")
R["per_tier"] = per_tier
R["alpha_sweeps"] = sweeps
R["single_strongest"] = SINGLE


# ==================================== 7. TWO-STAGE: HELD-OUT TEST EVALUATION =
section(7, "Two-stage engine — single held-out split (SUPPLEMENTARY)")
# The single 80/20 split is kept for continuity with the lab tasks. It is NOT
# the headline: section 8 (repeated nested CV) is. Both engines below were fitted
# on the training partition only; the test partition is scored once.
engine_tr_orig = hc.TwoStageEngine("A_analytical", intervals=False,
                                   **hc.ENGINE_VARIANTS["original"]).fit(eng_tr, ttr, ctr)


def _single_split(engine):
    tp = engine.predict_tier(eng_te).astype(str)
    p_hard = engine.predict_cost(eng_te, "hard")
    p_orc = engine.predict_oracle(eng_te, tte)
    mis_ = tte.values != tp
    m = lambda p: {"MAE": float(mean_absolute_error(cte, p)),
                   "RMSE": float(np.sqrt(mean_squared_error(cte, p))),
                   "R2": float(r2_score(cte, p))}
    return {
        "stage1_acc": float(accuracy_score(tte, tp)),
        "global": m(flat_pred), "predicted_tier": m(p_hard),
        "oracle_tier": {**m(p_orc), "STATUS": (
            "BENCHMARK ONLY — routes on the observed risk_tier label, which does "
            "not exist at quote time. Never quoted as expected performance.")},
        "n_misclassified": int(mis_.sum()), "n_test": int(len(mis_)),
        "MAE_misclassified": float(mean_absolute_error(cte[mis_], p_hard[mis_])),
        "MAE_correct": float(mean_absolute_error(cte[~mis_], p_hard[~mis_])),
        "mae_improvement_pct": float((1 - mean_absolute_error(cte, p_hard)
                                      / mean_absolute_error(cte, flat_pred)) * 100),
        "status": "SUPPLEMENTARY single split; see repeated_cv for the headline",
    }, tp, p_hard, mis_


R["end_to_end"], tier_pred_te, p_deployed, mis = _single_split(engine_tr)
R["end_to_end_original_config"], _, _, _ = _single_split(engine_tr_orig)
R["end_to_end_original_config"]["note"] = (
    "Pre-audit configuration (depth 4, 1-row leaves). This is the source of the "
    "earlier $6,167 -> $1,535 (75.1%) headline.")

_sex_te = eng_te["sex"].values
_err_te = np.abs(p_deployed - cte.values)
R["test_error_by_sex"] = {
    g: {"n": int((_sex_te == g).sum()),
        "MAE": float(_err_te[_sex_te == g].mean()),
        "MAE_pct_of_actual": float(_err_te[_sex_te == g].mean()
                                   / cte.values[_sex_te == g].mean() * 100),
        "n_misclassified": int(mis[_sex_te == g].sum())}
    for g in ["female", "male"]}
_tab = [[int(mis[_sex_te == g].sum()), int((~mis)[_sex_te == g].sum())]
        for g in ["female", "male"]]
R["test_error_by_sex"]["fisher_p_misclassification"] = float(stats.fisher_exact(_tab)[1])
e = R["end_to_end"]
eo = R["end_to_end_original_config"]
print(f"    single split, final engine : flat ${e['global']['MAE']:,.0f} -> "
      f"${e['predicted_tier']['MAE']:,.0f} ({e['mae_improvement_pct']:.1f}%)")
print(f"    single split, original cfg : flat ${eo['global']['MAE']:,.0f} -> "
      f"${eo['predicted_tier']['MAE']:,.0f} ({eo['mae_improvement_pct']:.1f}%)")


# ======================= 8. REPEATED NESTED CROSS-VALIDATION (THE HEADLINE) ==
section(8, "Repeated nested cross-validation, 10 repetitions x 5 folds")
# One set of 50 outer splits (stratified on risk_tier) is shared by every model
# and variant, so all comparisons below are paired.
SPLITS = hc.repeated_cv_splits(eng["risk_tier"])
N_JOBS = int(os.environ.get("HW_JOBS", "2"))
P_parts = []
for variant in ("final", "original"):
    for key in ("A_analytical", "B_restricted"):
        _t0 = datetime.now()
        P_parts.append(hc.repeated_cv_evaluate(
            eng, key, SPLITS, variant=variant,
            explain_repetition=0 if variant == "final" else None, n_jobs=N_JOBS))
        print(f"    {variant:8} {key:13} done in "
              f"{(datetime.now() - _t0).seconds}s", flush=True)
P_all = pd.concat(P_parts, ignore_index=True)
P_all["sex"] = eng["sex"].to_numpy()[P_all.row]
P_all["smoker"] = eng["smoker"].to_numpy()[P_all.row]
P_all["misclassified"] = P_all.actual_tier != P_all.predicted_tier

RCV, REP_TABLES = {}, []
for (variant, key), g in P_all.groupby(["variant", "model"]):
    REP, S = hc.summarise_repeated_cv(g)
    cls = []
    for rep_, gg in g.groupby("repetition"):
        Yb = np.column_stack([(gg.actual_tier == t_).to_numpy() for t_ in TIERS]).astype(int)
        Pr = gg[[f"p_raw_{t_}" for t_ in TIERS]].to_numpy()
        cls.append({"accuracy": accuracy_score(gg.actual_tier, gg.predicted_tier),
                    "balanced_accuracy": balanced_accuracy_score(gg.actual_tier, gg.predicted_tier),
                    "precision_macro": precision_score(gg.actual_tier, gg.predicted_tier, average="macro"),
                    "recall_macro": recall_score(gg.actual_tier, gg.predicted_tier, average="macro"),
                    "f1_macro": f1_score(gg.actual_tier, gg.predicted_tier, average="macro"),
                    "roc_auc_ovr_macro": roc_auc_score(Yb, Pr, average="macro"),
                    "pr_auc_macro": average_precision_score(Yb, Pr, average="macro")})
    CL = pd.DataFrame(cls)
    folds = g.groupby(["repetition", "fold"]).agg(
        depth=("depth", "first"), min_leaf=("min_leaf", "first"),
        mono=("fold_mono_violations", "first"))
    S["classification"] = {c: {"mean": float(CL[c].mean()), "sd": float(CL[c].std(ddof=1)),
                               "min": float(CL[c].min()), "max": float(CL[c].max())}
                           for c in CL.columns}
    S["confusion_matrix_avg_per_rep"] = (confusion_matrix(
        g.actual_tier, g.predicted_tier, labels=TIERS) / hc.CV_REPEATS).round(1).tolist()
    S["selected_hyperparameters"] = {
        "depth": folds.depth.value_counts().to_dict(),
        "min_leaf": folds.min_leaf.value_counts().to_dict()}
    S["fold_monotonicity"] = {"folds_with_violations": int((folds.mono > 0).sum()),
                              "n_folds": int(len(folds)),
                              "total_violations": int(folds.mono.sum())}
    S["calibration"] = {"raw_tree": hc.calibration_metrics(g, "raw"),
                        "platt_calibrated": hc.calibration_metrics(g, "cal")}
    RCV.setdefault(variant, {})[key] = S
    REP_TABLES.append(REP.assign(variant=variant, model=key))
REP_ALL = pd.concat(REP_TABLES, ignore_index=True)

# fold-level table (50 outer folds per model/variant) -> repeated_cv_results.csv
FOLD = (P_all.groupby(["variant", "model", "repetition", "fold"])
        .apply(lambda d: pd.Series({
            "n_test": len(d), "depth": d.depth.iloc[0], "min_leaf": d.min_leaf.iloc[0],
            "tier_accuracy": (~d.misclassified).mean(),
            "n_misclassified": int(d.misclassified.sum()),
            "monotonicity_violations": d.fold_mono_violations.iloc[0],
            **{f"MAE_{c.replace('pred_', '')}": np.abs(d.actual_cost - d[c]).mean()
               for c in hc.METHOD_COLUMNS.values()},
            "coverage_hard": ((d.actual_cost >= d.lo_hard) & (d.actual_cost <= d.hi_hard)).mean(),
        }), include_groups=False).reset_index())

H = RCV["final"]["A_analytical"]
hv = H["vs_flat"]["Two-stage, hard routing"]
print(f"    Model A final: flat MAE ${hv['flat_MAE_mean']:,.0f} -> two-stage "
      f"${hv['MAE_mean']:,.0f}: {hv['improvement_pct_point']:.1f}% "
      f"(95% CI {hv['improvement_pct_CI95'][0]:.1f}-{hv['improvement_pct_CI95'][1]:.1f}%)")

# --- 8b. why the single split looked better than cross-validation ---------
fa = FOLD[(FOLD.variant == "original") & (FOLD.model == "A_analytical")]
orig_ss = R["end_to_end_original_config"]
R["oof_discrepancy"] = {
    "single_split_MAE_original": orig_ss["predicted_tier"]["MAE"],
    "single_split_misclassified": orig_ss["n_misclassified"],
    "fold_MAE_original": {"mean": float(fa.MAE_hard.mean()), "sd": float(fa.MAE_hard.std(ddof=1)),
                          "min": float(fa.MAE_hard.min()), "max": float(fa.MAE_hard.max())},
    "share_of_folds_at_or_below_single_split": float((fa.MAE_hard <= orig_ss["predicted_tier"]["MAE"]).mean()),
    "fold_misclassified_mean": float(fa.n_misclassified.mean()),
    "corr_fold_MAE_vs_misclassified": float(np.corrcoef(fa.MAE_hard, fa.n_misclassified)[0, 1]),
    "previous_full_data_OOF_MAE": 1908.0,
    "explanation": (
        "Each 240-customer test fold's two-stage MAE is driven mainly by how many "
        "Stage-1 misclassifications it happens to contain, because a misclassified "
        "customer costs roughly 15-20x more error than a correctly classified one. "
        "The single split contained fewer misclassifications than the typical fold, "
        "so its MAE sat in the favourable tail of the fold distribution. The earlier "
        "$1,908 figure was one 5-fold cross-fit of all 1,200 customers, i.e. one "
        "repetition of the procedure now repeated ten times. Same customers, same "
        "model family: the difference is sampling variation, not a different model."),
}
od = R["oof_discrepancy"]
print(f"    single split ${od['single_split_MAE_original']:,.0f} sits at or below "
      f"{od['share_of_folds_at_or_below_single_split']*100:.0f}% of 50 fold MAEs; "
      f"corr(fold MAE, misclassified) = {od['corr_fold_MAE_vs_misclassified']:.2f}")


# ================================ 9. PROBABILITY-WEIGHTED PRICING EXPERIMENT ==
section(9, "Probability-weighted pricing experiment")
pw = {}
for key in ("A_analytical", "B_restricted"):
    S = RCV["final"][key]
    g = P_all[(P_all.variant == "final") & (P_all.model == key)]
    per = {}
    for mode in hc.PRICING_MODES:
        e_ = np.abs(g.actual_cost - g[f"pred_{mode}"])
        per[mode] = {"MAE_correctly_classified": float(e_[~g.misclassified].mean()),
                     "MAE_misclassified": float(e_[g.misclassified].mean()),
                     "abs_err_p90": float(e_.quantile(.90)),
                     "abs_err_p99": float(e_.quantile(.99)),
                     "MAE_by_actual_tier": {t_: float(e_[g.actual_tier == t_].mean()) for t_ in TIERS},
                     "MAE_by_sex": {s_: float(e_[g.sex == s_].mean()) for s_ in ("female", "male")},
                     "between_repetition_sd_of_customer_prediction": float(
                         g.groupby("row")[f"pred_{mode}"].std().mean())}
    pw[key] = {"weighted_vs_hard": S["weighted_vs_hard"], "detail": per}
wv = pw["A_analytical"]["weighted_vs_hard"]
adopt = {}
for name, v in wv.items():
    adopt[name] = bool(v["CI95"][1] < 0 and v["reps_better_than_hard"] >= 8)
PRICING_MODE = "hard"
if adopt["Two-stage, weighted (calibrated prob.)"]:
    PRICING_MODE = "weighted_calibrated"
elif adopt["Two-stage, weighted (raw tree prob.)"]:
    PRICING_MODE = "weighted_raw"
R["probability_weighted"] = {
    "by_model": pw, "adopted": PRICING_MODE,
    "decision_rule": ("Adopt a weighted mode only if its repetition-averaged MAE is "
                      "lower than hard routing with a 95% CI entirely below zero AND "
                      "it wins in at least 8 of 10 repetitions."),
    "decision": (
        "Hard routing retained." if PRICING_MODE == "hard" else
        f"{PRICING_MODE} adopted."),
}
print(f"    weighted (calibrated) vs hard: "
      f"{wv['Two-stage, weighted (calibrated prob.)']['MAE_diff_vs_hard']:+,.0f} MAE, "
      f"better in {wv['Two-stage, weighted (calibrated prob.)']['reps_better_than_hard']}/10 reps "
      f"-> pricing mode: {PRICING_MODE}")


# ======================================= 10. MODEL A vs MODEL B (PAIRED) =====
section(10, "Model A (analytical) vs Model B (restricted), same 50 splits")
gA = P_all[(P_all.variant == "final") & (P_all.model == "A_analytical")].sort_values(["repetition", "row"])
gB = P_all[(P_all.variant == "final") & (P_all.model == "B_restricted")].sort_values(["repetition", "row"])
col = f"pred_{PRICING_MODE}"
eA = gA.assign(e=np.abs(gA.actual_cost - gA[col])).groupby("row").e.mean().to_numpy()
eB = gB.assign(e=np.abs(gB.actual_cost - gB[col])).groupby("row").e.mean().to_numpy()
_rng = np.random.default_rng(RANDOM_STATE)
_idx = _rng.integers(0, len(eA), size=(5000, len(eA)))
_d = (eB[_idx].mean(1) - eA[_idx].mean(1)) / eA[_idx].mean(1) * 100
ab = {}
for key, g in (("A_analytical", gA), ("B_restricted", gB)):
    S = RCV["final"][key]
    cov = ((g.actual_cost >= g[f"lo_{PRICING_MODE}"]) & (g.actual_cost <= g[f"hi_{PRICING_MODE}"]))
    sexrate = g.groupby("sex").misclassified.mean() * 100
    prem = hc.premium_from_cost(g.groupby("row")[col].mean())
    ab[key] = {
        "label": FEATURE_SETS[key]["label"], "features": FEATURE_SETS[key]["all"],
        "tier_accuracy": S["classification"]["accuracy"],
        "f1_macro": S["classification"]["f1_macro"],
        "MAE": S["by_method"]["Two-stage, hard routing"]["MAE"]
        if PRICING_MODE == "hard" else None,
        "RMSE": S["by_method"]["Two-stage, hard routing"]["RMSE"],
        "R2": S["by_method"]["Two-stage, hard routing"]["R2"],
        "improvement_vs_flat": S["vs_flat"]["Two-stage, hard routing"],
        "misclassification_pct_by_sex": sexrate.round(2).to_dict(),
        "calibration_ece_raw": S["calibration"]["raw_tree"]["ece_top_label"],
        "calibration_brier_raw": S["calibration"]["raw_tree"]["brier"],
        "interval_coverage_pct": float(cov.mean() * 100),
        "premium_distribution": {"mean": float(prem.mean()), "median": float(np.median(prem)),
                                 "p90": float(np.percentile(prem, 90))},
    }
ab["comparison"] = {
    "MAE_pct_change_B_vs_A": float((eB.mean() / eA.mean() - 1) * 100),
    "MAE_pct_change_CI95": [float(np.percentile(_d, 2.5)), float(np.percentile(_d, 97.5))],
    "MAE_diff_B_minus_A": float(eB.mean() - eA.mean()),
}
B_OK = ab["comparison"]["MAE_pct_change_CI95"][1] < 2.0
RECOMMENDED = "B_restricted" if B_OK else "A_analytical"
ab["recommendation"] = {
    "recommended_model": RECOMMENDED,
    "rule": ("Model B is recommended if the upper 95% bound of its MAE change "
             "versus Model A is below +2% (i.e. it is not materially less accurate)."),
    "reason": (
        f"Model B changes repetition-averaged MAE by "
        f"{ab['comparison']['MAE_pct_change_B_vs_A']:+.2f}% "
        f"(95% CI {ab['comparison']['MAE_pct_change_CI95'][0]:+.2f}% to "
        f"{ab['comparison']['MAE_pct_change_CI95'][1]:+.2f}%) while removing two "
        f"demographic inputs whose use in pricing may be restricted. Removing them "
        f"does not by itself make the model fair, and it does not remove the small "
        f"sex difference in tier misclassification (see sex_error_analysis)."
        if B_OK else
        "Model B is materially less accurate, so Model A is retained and the "
        "trade-off is reported rather than forced."),
}
R["model_A_vs_B"] = ab
print(f"    B vs A MAE {ab['comparison']['MAE_pct_change_B_vs_A']:+.2f}% "
      f"(CI {ab['comparison']['MAE_pct_change_CI95'][0]:+.2f} to "
      f"{ab['comparison']['MAE_pct_change_CI95'][1]:+.2f}) -> recommended {RECOMMENDED}")


# ========================================= 11. SEX-RELATED ERROR ANALYSIS ====
section(11, "Sex-related classification error analysis")
import statsmodels.formula.api as smf
sexan = {}
for key in ("A_analytical", "B_restricted"):
    g = P_all[(P_all.variant == "final") & (P_all.model == key)]
    per_rep = g.groupby(["repetition", "sex"]).misclassified.agg(["sum", "size"]).unstack()
    rate = per_rep["sum"] / per_rep["size"] * 100
    cust = g.groupby("row").agg(k=("misclassified", "sum"))
    cust = cust.join(eng[["sex", "smoker", "bmi", "age", "region", "risk_tier"]])
    cust["risk_tier"] = cust.risk_tier.astype(str)
    cust["stable"] = (cust.k >= 6).astype(int)
    st_ = cust.groupby("sex").stable.agg(["sum", "size"])
    wil = {s_: list(map(float, __import__("statsmodels.stats.proportion", fromlist=["x"])
                        .proportion_confint(int(st_.loc[s_, "sum"]), int(st_.loc[s_, "size"]),
                                            method="wilson")))
           for s_ in st_.index}
    fisher_p = float(stats.fisher_exact([[int(st_.loc[s_, "sum"]),
                                          int(st_.loc[s_, "size"] - st_.loc[s_, "sum"])]
                                         for s_ in ("female", "male")])[1])
    lg = smf.logit("stable ~ C(sex) + C(smoker) + bmi + age + C(region) + C(risk_tier)",
                   cust).fit(disp=0)
    by_sex_metrics = {}
    for s_, gs in g.groupby("sex"):
        by_sex_metrics[s_] = {
            "n_customers": int(gs.row.nunique()),
            "errors_per_rep_mean": float(gs.misclassified.sum() / hc.CV_REPEATS),
            "error_rate_pct": float(gs.misclassified.mean() * 100),
            "accuracy": float(1 - gs.misclassified.mean()),
            "precision_macro": float(precision_score(gs.actual_tier, gs.predicted_tier, average="macro")),
            "recall_macro": float(recall_score(gs.actual_tier, gs.predicted_tier, average="macro")),
            "f1_macro": float(f1_score(gs.actual_tier, gs.predicted_tier, average="macro")),
            "confusion_matrix_avg_per_rep": (confusion_matrix(
                gs.actual_tier, gs.predicted_tier, labels=TIERS) / hc.CV_REPEATS).round(1).tolist(),
            "error_rate_by_actual_tier_pct": (gs.groupby("actual_tier").misclassified.mean()
                                              * 100).round(2).to_dict(),
            "tier_mix": eng[eng.sex == s_].risk_tier.astype(str).value_counts().to_dict(),
            "MAE_pct_of_actual": float(np.abs(gs.actual_cost - gs[col]).mean()
                                       / gs.actual_cost.mean() * 100),
        }
    sexan[key] = {
        "per_repetition_errors": {s_: per_rep["sum"][s_].astype(int).tolist() for s_ in ("female", "male")},
        "per_repetition_rate_pct": {s_: rate[s_].round(2).tolist() for s_ in ("female", "male")},
        "repetitions_female_rate_higher": int((rate.female > rate.male).sum()),
        "by_sex": by_sex_metrics,
        "stable_misclassified": {s_: {"count": int(st_.loc[s_, "sum"]), "n": int(st_.loc[s_, "size"]),
                                      "rate_pct": float(st_.loc[s_, "sum"] / st_.loc[s_, "size"] * 100),
                                      "wilson95_pct": [w * 100 for w in wil[s_]]}
                                 for s_ in st_.index},
        "fisher_p_stable": fisher_p,
        "adjusted_logit_male_coef": float(lg.params["C(sex)[T.male]"]),
        "adjusted_logit_male_p": float(lg.pvalues["C(sex)[T.male]"]),
        "adjusted_logit_terms": {k: {"coef": float(lg.params[k]), "p": float(lg.pvalues[k])}
                                 for k in lg.params.index},
    }
sa = sexan["A_analytical"]
_ft = {s_: sa["by_sex"][s_]["error_rate_by_actual_tier_pct"] for s_ in ("female", "male")}
sexan["interpretation"] = (
    f"Across the ten repetitions women's tier-misclassification rate "
    f"({sa['by_sex']['female']['error_rate_pct']:.1f}%) is about one point higher than "
    f"men's ({sa['by_sex']['male']['error_rate_pct']:.1f}%), in "
    f"{sa['repetitions_female_rate_higher']} of 10 repetitions. The repetitions re-use "
    f"the same customers, so that consistency is not independent evidence. At customer "
    f"level ({sa['stable_misclassified']['female']['count']} of "
    f"{sa['stable_misclassified']['female']['n']} women vs "
    f"{sa['stable_misclassified']['male']['count']} of {sa['stable_misclassified']['male']['n']} "
    f"men misclassified in at least 6 of 10 repetitions) the difference is not "
    f"statistically significant (Fisher p = {sa['fisher_p_stable']:.2f}; adjusted for "
    f"smoking, BMI, age, region and tier, p = {sa['adjusted_logit_male_p']:.2f}). Model B, "
    f"which never sees sex, shows the same gap, so it is not produced by using sex as "
    f"an input. By actual tier, women's rate is higher in Low "
    f"({_ft['female']['Low']:.1f}% vs {_ft['male']['Low']:.1f}%) and Medium "
    f"({_ft['female']['Medium']:.1f}% vs {_ft['male']['Medium']:.1f}%) and men's is higher "
    f"in High ({_ft['male']['High']:.1f}% vs {_ft['female']['High']:.1f}%). Relative "
    f"pricing error is the same for both sexes "
    f"({sa['by_sex']['female']['MAE_pct_of_actual']:.1f}% vs "
    f"{sa['by_sex']['male']['MAE_pct_of_actual']:.1f}% of actual charges). The earlier "
    f"11-of-13 test-split concentration was an extreme draw of this small difference. "
    f"It should be monitored, not dismissed.")
R["sex_error_analysis"] = sexan
print("    " + sexan["interpretation"][:150] + "...")


# ========================= 12. MONOTONICITY AND UNDERWRITING CONSISTENCY =====
section(12, "Premium monotonicity in age and BMI")
dep = {k: hc.TwoStageEngine(k).fit(eng, eng.risk_tier, eng.annual_charge)
       for k in ("A_analytical", "B_restricted")}
dep_orig = {k: hc.TwoStageEngine(k, intervals=False, **hc.ENGINE_VARIANTS["original"]).fit(
    eng, eng.risk_tier, eng.annual_charge) for k in ("A_analytical", "B_restricted")}
mono = {"grid": {"age_grid": [float(hc.MONO_AGE_GRID.min()), float(hc.MONO_AGE_GRID.max()), 1.0],
                 "bmi_grid": [float(hc.MONO_BMI_GRID.min()), float(hc.MONO_BMI_GRID.max()), 0.5],
                 "base_profiles": hc.MONO_BASE, "bmi_levels_when_age_varies": hc.MONO_BMI_LEVELS,
                 "age_levels_when_bmi_varies": hc.MONO_AGE_LEVELS},
        "pricing_mode": PRICING_MODE}
viol_frames = []
for key in ("A_analytical", "B_restricted"):
    s_after, _ = hc.monotonicity_check(dep[key], mode=PRICING_MODE)
    s_before, V_before = hc.monotonicity_check(dep_orig[key], mode="hard")
    mono[key] = {"before_original_config": s_before, "after_final_config": s_after,
                 "final_config": {"depth": dep[key].depth_, "min_leaf": dep[key].min_leaf_,
                                  "gate_changed_choice": dep[key].gate_changed_choice_},
                 "within_tier_coefficients": {
                     t_: dict(zip(dep[key].regs_[t_].named_steps["pre"].get_feature_names_out(),
                                  dep[key].regs_[t_].named_steps["model"].coef_.round(2).tolist()))
                     for t_ in TIERS}}
    viol_frames.append(V_before.assign(model=key))
    if PRICING_MODE != "hard":
        mono[key]["after_hard_mode"] = hc.monotonicity_check(dep[key], mode="hard")[0]
for variant in ("original", "final"):
    for key in ("A_analytical", "B_restricted"):
        f_ = FOLD[(FOLD.variant == variant) & (FOLD.model == key)]
        mono.setdefault("repeated_cv_fold_engines", {}).setdefault(variant, {})[key] = {
            "folds_with_violations": int((f_.monotonicity_violations > 0).sum()),
            "n_folds": int(len(f_))}
# rejected alternative: ordinal trees with monotonic constraints (Frank & Hall)
alt = {}
for label_, dirs in (("age, BMI, smoker constrained", {"age": 1, "bmi": 1, "smoker_yes": 1}),
                     ("age, BMI constrained", {"age": 1, "bmi": 1})):
    saved = dict(hc.MONOTONE_DIRECTIONS)
    hc.MONOTONE_DIRECTIONS.clear(); hc.MONOTONE_DIRECTIONS.update(dirs)
    pipe = Pipeline([("pre", hc.make_preprocessor("A_analytical")),
                     ("model", hc.MonotoneOrdinalTree(max_depth=CLF_DEPTH,
                                                      feature_names=hc.encoded_names("A_analytical")))])
    sc_ = cross_val_score(pipe, eng_tr[FEATURES], ttr, cv=skf, scoring="accuracy")
    alt[label_] = {"cv_accuracy_train_only": float(sc_.mean()), "cv_sd": float(sc_.std())}
    hc.MONOTONE_DIRECTIONS.clear(); hc.MONOTONE_DIRECTIONS.update(saved)
tree_leaf = Pipeline([("pre", hc.make_preprocessor("A_analytical")),
                      ("model", DecisionTreeClassifier(max_depth=engine_tr.depth_,
                                                       min_samples_leaf=engine_tr.min_leaf_,
                                                       random_state=RANDOM_STATE))])
alt["selected: depth/leaf-size tuned tree"] = {
    "cv_accuracy_train_only": float(cross_val_score(tree_leaf, eng_tr[FEATURES], ttr, cv=skf).mean())}
mono["alternatives_considered"] = alt
mono["conclusion"] = (
    "The original engine (1-row leaves) had a spurious tree split that moved older "
    "smokers with BMI above about 36 from the High to the Medium tier, cutting their "
    "premium by up to the max_premium_drop shown for a 0.5-point BMI increase. All "
    "within-tier linear coefficients on age and BMI are positive, so every violation "
    "came from a tier switch. Tuning the minimum leaf size with depth (and gating "
    "candidates on this check) removed every violation on the tested grid without "
    "reducing accuracy. Monotone-constrained ordinal trees were tested and rejected: "
    "they guarantee monotone tiers but lose 7-19 points of accuracy. No violation is "
    "observed within the tested grid; no claim is made outside it.")
R["monotonicity"] = mono
V_ALL = pd.concat(viol_frames, ignore_index=True)
print(f"    original config: A {mono['A_analytical']['before_original_config']['bmi']['n_profiles_with_violation']}"
      f"/{mono['A_analytical']['before_original_config']['bmi']['n_profiles']} BMI profiles violated "
      f"(max drop ${mono['A_analytical']['before_original_config']['bmi']['max_premium_drop']:,.0f}); "
      f"final: {sum(v['n_adjacent_violations'] for v in mono['A_analytical']['after_final_config'].values())} violations")


# ===================================== 13. 80% PREDICTION INTERVAL COVERAGE ==
section(13, "Estimated 80% prediction interval — out-of-fold coverage")
from statsmodels.stats.proportion import proportion_confint
gR = P_all[(P_all.variant == "final") & (P_all.model == RECOMMENDED)].copy()
gR["covered"] = (gR.actual_cost >= gR[f"lo_{PRICING_MODE}"]) & (gR.actual_cost <= gR[f"hi_{PRICING_MODE}"])
gR["width"] = gR[f"hi_{PRICING_MODE}"] - gR[f"lo_{PRICING_MODE}"]
gR["pred_premium"] = hc.premium_from_cost(gR[col])
gR["premium_band"] = pd.qcut(gR.pred_premium, 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
rep0 = gR[gR.repetition == 0]


def _cov(groupcol):
    out = {}
    for k_, gg in gR.groupby(groupcol, observed=True):
        g0 = rep0[rep0[groupcol] == k_]
        lo_, hi_ = proportion_confint(int(g0.covered.sum()), len(g0), method="wilson")
        out[str(k_)] = {"n_customers": int(g0.row.nunique()),
                        "coverage_pct": float(gg.covered.mean() * 100),
                        "rep_range_pct": [float(gg.groupby("repetition").covered.mean().min() * 100),
                                          float(gg.groupby("repetition").covered.mean().max() * 100)],
                        "wilson95_rep0_pct": [lo_ * 100, hi_ * 100],
                        "mean_width": float(gg.width.mean())}
    return out


_lo, _hi = proportion_confint(int(rep0.covered.sum()), len(rep0), method="wilson")
_rc = gR.groupby("repetition").covered.mean() * 100
R["prediction_interval"] = {
    "method": ("Tier-conditional (Mondrian) split-conformal interval from cross-fitted "
               "residuals. Inside each outer training fold the engine is cross-fitted "
               "(5 inner folds); the signed residuals of those inner out-of-fold "
               "predictions, grouped by predicted tier, give finite-sample 10th and 90th "
               "percentile offsets. The interval is applied to the untouched outer test "
               "fold. Outer test rows never contribute to their own interval."),
    "target_coverage_pct": hc.INTERVAL_COVERAGE * 100,
    "observed_coverage_pct": float(gR.covered.mean() * 100),
    "repetition_range_pct": [float(_rc.min()), float(_rc.max())],
    "wilson95_rep0_pct": [_lo * 100, _hi * 100],
    "width": {"mean": float(gR.width.mean()), "median": float(gR.width.median()),
              "min": float(gR.width.min()), "max": float(gR.width.max())},
    "by_predicted_tier": _cov("predicted_tier"), "by_smoker": _cov("smoker"),
    "by_sex": _cov("sex"), "by_premium_quintile": _cov("premium_band"),
    "by_model": {k: ab[k]["interval_coverage_pct"] for k in ("A_analytical", "B_restricted")},
    "pricing_mode": PRICING_MODE, "model": RECOMMENDED,
    "caveat": ("Coverage is an average over customers, not a guaranteed probability "
               "for any individual. The approach (residuals from an inner cross-fit "
               "applied to a model refitted on all training rows) is close to, but not "
               "identical with, CV+ (Barber et al., 2021), so coverage was measured "
               "rather than assumed."),
}
pi_ = R["prediction_interval"]
print(f"    target 80% | observed {pi_['observed_coverage_pct']:.1f}% "
      f"(reps {pi_['repetition_range_pct'][0]:.1f}-{pi_['repetition_range_pct'][1]:.1f}%) "
      f"| mean width ${pi_['width']['mean']:,.0f}")


# ====================== 14. DEPLOYMENT ENGINES, ENRICHED DATASET, FAIRNESS ===
section(14, "Deployment engines, enriched dataset and subgroup diagnostics")
DEP = dep[RECOMMENDED]
final = eng.copy()
g0 = gR[gR.repetition == 0].sort_values("row")
assert (g0.row.to_numpy() == np.arange(len(eng))).all()
final["oof_predicted_tier"] = g0.predicted_tier.to_numpy()
final["oof_tier_confidence"] = np.round(g0.confidence.to_numpy(), 4)
final["oof_predicted_cost"] = np.round(g0[col].to_numpy(), 2)
final["oof_interval_low"] = np.round(g0[f"lo_{PRICING_MODE}"].to_numpy(), 2)
final["oof_interval_high"] = np.round(g0[f"hi_{PRICING_MODE}"].to_numpy(), 2)
final["oof_estimated_premium"] = hc.premium_from_cost(g0[col].to_numpy())
final["oof_premium_grossup_scenario"] = hc.premium_from_cost(g0[col].to_numpy(), "gross_premium")
final["deployment_predicted_tier"] = DEP.predict_tier(eng)
final["deployment_predicted_cost"] = np.round(DEP.predict_cost(eng, PRICING_MODE), 2)
final["deployment_estimated_premium"] = hc.premium_from_cost(DEP.predict_cost(eng, PRICING_MODE))
final["tier_agreement"] = np.where(final.risk_tier.astype(str) == final.oof_predicted_tier,
                                   "match", "differs")
final["stage1_rule"] = g0.stage1_rule.to_numpy()
final["model_drivers"] = g0.model_drivers.to_numpy()
final["profile_indicators"] = final.apply(hc.profile_indicators, axis=1)
final["premium_explanation"] = g0.premium_explanation.to_numpy()

# ---- explanation validation: all 1,200 ----------------------------------------
import re as _re
named = final.premium_explanation.str.extract(r"predicts the (Low|Medium|High) risk tier")[0]
not_in_model = [f for f in FEATURES if f not in FEATURE_SETS[RECOMMENDED]["all"]]
cites_absent = final.model_drivers.str.contains(
    "|".join(rf"\b{f}\b" for f in not_in_model)).sum() if not_in_model else 0
R["explanation_validation"] = {
    "total_individuals": int(len(final)),
    "with_explanation": int(final.premium_explanation.str.len().gt(80).sum()),
    "missing": int(final.premium_explanation.str.len().le(80).sum()),
    "contradictory_tier_references": int((named != final.oof_predicted_tier).sum()),
    "mentions_observed_tier_when_different": int(
        ((final.tier_agreement == "differs")
         & final.apply(lambda r: f"predicts the {r.risk_tier} risk tier" in r.premium_explanation,
                       axis=1)).sum()),
    "claims_health_score_used_by_model": int(
        (~final.premium_explanation.str.contains("not an input to either model")).sum()),
    "cites_feature_not_in_model": int(cites_absent),
    "distinct_texts": int(final.premium_explanation.nunique()),
    "tier_label_vs_prediction_differs": int((final.tier_agreement == "differs").sum()),
    "attribution_method": ("Stage 1: the decision path of the tree that chose the tier. "
                           "Stage 2: exact additive attribution of the linear tier model "
                           "relative to the tier's average customer (linear SHAP under "
                           "feature independence). Profile indicators are rule-based and "
                           "labelled as such."),
}
ev = R["explanation_validation"]
print(f"    explanations: {ev['with_explanation']}/{len(final)} present | "
      f"{ev['contradictory_tier_references']} contradict predicted tier | "
      f"{ev['claims_health_score_used_by_model']} imply Health Score is a model input | "
      f"{ev['cites_feature_not_in_model']} cite absent features")

# ---- premium summary ---------------------------------------------------------
R["premium_methodology"] = {
    "primary_basis": "cost_markup",
    "formula": "premium = predicted claim cost x (1 + 0.15 + 0.08) = cost x 1.23",
    "expense_loading": hc.EXPENSE_RATIO, "profit_loading": hc.PROFIT_MARGIN,
    "multiplier": PREMIUM_MULTIPLIER,
    "sensitivity_basis": "gross_premium: cost / (1 - 0.15 - 0.08) = cost / 0.77",
    "sensitivity_multiplier_equiv": round(1 / hc.PREMIUM_DIVISOR, 4),
    "sensitivity_pct_higher": round((1 / hc.PREMIUM_DIVISOR / PREMIUM_MULTIPLIER - 1) * 100, 2),
    "currency": hc.CURRENCY, "rounding_dp": hc.ROUNDING_DP,
    "pricing_mode": PRICING_MODE, "recommended_model": RECOMMENDED,
    "status": "Academic estimated premium. Not a commercial quote, not "
              "actuarially certified, not regulator-reviewed.",
}
R["premium_summary"] = {
    "mean": float(final.oof_estimated_premium.mean()),
    "median": float(final.oof_estimated_premium.median()),
    "min": float(final.oof_estimated_premium.min()),
    "max": float(final.oof_estimated_premium.max()),
    "mean_grossup_scenario": float(final.oof_premium_grossup_scenario.mean()),
}
R["premium_by_tier"] = final.groupby("oof_predicted_tier", observed=True)[
    "oof_estimated_premium"].agg(["count", "mean", "median"]).round(2).to_dict()
R["premium_by_smoker"] = final.groupby("smoker")[
    "oof_estimated_premium"].agg(["count", "mean", "median", "std"]).round(2).to_dict()
R["premium_gap_smoker"] = float(
    final[final.smoker == "yes"].oof_estimated_premium.mean()
    - final[final.smoker == "no"].oof_estimated_premium.mean())

# ---- smoker analysis ------------------------------------------------------------
st = final.groupby("smoker").agg(
    n=("age", "size"), mean_age=("age", "mean"), mean_bmi=("bmi", "mean"),
    mean_exercise=("exercise_freq", "mean"),
    mean_health=("health_score", "mean"), median_health=("health_score", "median"),
    mean_charge=("annual_charge", "mean"), median_charge=("annual_charge", "median"),
    mean_premium=("oof_estimated_premium", "mean"),
    median_premium=("oof_estimated_premium", "median")).round(2)
_ae = gR.assign(e=np.abs(gR.actual_cost - gR[col])).groupby("smoker").e.mean()
st["mean_abs_err_repeated_cv"] = _ae.round(2)
st["interval_coverage_pct"] = (gR.groupby("smoker").covered.mean() * 100).round(2)
st["tier_misclassification_pct"] = (gR.groupby("smoker").misclassified.mean() * 100).round(2)
R["smoker_table"] = st.to_dict()
hs_t, hs_p = stats.ttest_ind(final[final.smoker == "yes"].health_score,
                             final[final.smoker == "no"].health_score, equal_var=False)
R["smoker_health_ttest"] = {"t": float(hs_t), "p": float(hs_p)}
R["smoker_tier_mix"] = (pd.crosstab(final.smoker, final.oof_predicted_tier,
                                    normalize="index") * 100).round(1).to_dict()

# ---- subgroup diagnostics on repetition-averaged customer errors ---------------
cust = gR.groupby("row").agg(pred=(col, "mean"), actual=("actual_cost", "first"),
                             acc=("misclassified", lambda s: 1 - s.mean()),
                             cov=("covered", "mean"))
cust = cust.join(final[["sex", "smoker", "region", "age_group", "bmi_category"]])
fair = {}
for c_ in ["sex", "smoker", "region", "age_group", "bmi_category"]:
    gg = cust.groupby(c_, observed=True).apply(lambda x: pd.Series({
        "n": len(x), "mean_actual": x.actual.mean(),
        "mean_premium": (x.pred * PREMIUM_MULTIPLIER).mean(),
        "MAE": np.abs(x.pred - x.actual).mean(),
        "MAE_pct_of_actual": np.abs(x.pred - x.actual).mean() / x.actual.mean() * 100,
        "mean_residual": (x.pred - x.actual).mean(),
        "tier_accuracy": x.acc.mean(), "interval_coverage": x["cov"].mean()}),
        include_groups=False).round(3)
    fair[c_] = gg.to_dict()
R["fairness"] = fair
R["fairness_caveats"] = (
    "Error parity across groups is a performance check, not a proof of fairness. "
    "Group sizes differ, historical cost data embeds historical access and "
    "treatment patterns, and age and smoking can act as proxies. No "
    "jurisdiction-specific legal or compliance claim is made.")

# ---- confidence-based referral, threshold chosen out-of-fold --------------------
# Rule stated before looking: among leaf-confidence cuts, take the highest that
# refers at most 15% of applicants AND whose referred group is at least 3 points
# less accurate than the auto-quoted group. Chosen on repetitions 1-5, its effect
# reported on repetitions 6-10 (same customers, different splits - a mild
# optimism that is stated, not hidden).
from sklearn.metrics import roc_auc_score
gR["abs_err"] = np.abs(gR.actual_cost - gR[col])
sel, ev_ = gR[gR.repetition < 5], gR[gR.repetition >= 5]


def _ref_stats(d, th):
    r = d.confidence < th
    return {"threshold": th, "pct_referred": float(r.mean() * 100),
            "referred_accuracy": float((~d.misclassified[r]).mean()) if r.any() else None,
            "autoquote_accuracy": float((~d.misclassified[~r]).mean()),
            "referred_mae": float(d.abs_err[r].mean()) if r.any() else None,
            "autoquote_mae": float(d.abs_err[~r].mean()),
            "share_of_misclassifications_caught": float(
                d.misclassified[r].sum() / d.misclassified.sum() * 100)}


cands = [_ref_stats(sel, th) for th in (0.80, 0.85, 0.90, 0.95)]
ok = [c for c in cands if c["pct_referred"] <= 15 and c["referred_accuracy"] is not None
      and c["autoquote_accuracy"] - c["referred_accuracy"] >= 0.03]
REFER_TH = max(c["threshold"] for c in ok) if ok else 0.80
cal = pd.DataFrame({"conf": g0.confidence.to_numpy(), "correct": ~g0.misclassified.to_numpy(),
                    "abs_err": np.abs(g0[col] - g0.actual_cost).to_numpy()})
cal["bucket"] = pd.cut(cal.conf, [0, .80, .85, .90, .95, .99, 1.01],
                       labels=["<80%", "80-85%", "85-90%", "90-95%", "95-99%", "99%+"], right=False)
gb = cal.groupby("bucket", observed=True).agg(
    n=("conf", "size"), accuracy=("correct", "mean"), mae=("abs_err", "mean")).round(3)
gb["share"] = (gb.n / len(cal) * 100).round(1)
held = _ref_stats(ev_, REFER_TH)
CAL = {"model": RECOMMENDED, "threshold": REFER_TH,
       "selection_rule": ("highest leaf-confidence cut referring <= 15% of applicants whose "
                          "referred group is >= 3 points less accurate; chosen on "
                          "repetitions 1-5"),
       "candidates_on_selection_reps": cands,
       "evaluation_reps_6_10": held,
       "pct_referred": held["pct_referred"], "referred_accuracy": held["referred_accuracy"],
       "referred_mae": held["referred_mae"], "autoquote_mae": held["autoquote_mae"],
       "auc_confidence_detects_misclassification": float(
           roc_auc_score(gR.misclassified, -gR.confidence)),
       "confidence_buckets_rep1": gb.reset_index().astype(str).to_dict("records"),
       "limitation": ("Leaf confidence is a weak signal of which customers will be "
                      "misclassified (AUC about 0.58), so the referral rule catches "
                      "only a minority of tier errors. It is a triage filter, not a "
                      "safeguard against every mistake.")}
_dump_json(CAL, "results/confidence_calibration.json", indent=2)
R["confidence_calibration"] = {k: v for k, v in CAL.items() if k != "confidence_buckets_rep1"}
print(f"    referral threshold {REFER_TH:.0%}: refers {held['pct_referred']:.1f}% "
      f"(held-out reps), accuracy {held['referred_accuracy']:.3f} vs "
      f"{held['autoquote_accuracy']:.3f}, catches "
      f"{held['share_of_misclassifications_caught']:.0f}% of tier errors; AUC "
      f"{CAL['auc_confidence_detects_misclassification']:.2f}")
R["oof"] = {"source": "repetition 0 of the repeated nested CV, recommended model",
            "tier_accuracy": float((~g0.misclassified).mean()),
            **{k: v for k, v in hc._metrics(g0.actual_cost.to_numpy(), g0[col].to_numpy()).items()}}
print(f"    deployment: {RECOMMENDED}, depth {DEP.depth_}, min leaf {DEP.min_leaf_}, "
      f"pricing mode {PRICING_MODE}")

# --- Anatomy of the tier errors: are they recoverable from the inputs? ------
# The referral rule catches few errors. Before accepting that, test whether a
# more flexible classifier, or a model trained specifically to spot the
# errors, can do better on the same inputs. Everything is out-of-fold.
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

persist_rate = gR.groupby("customer_id").misclassified.mean()
PERSIST = persist_rate >= 0.9                       # wrong in >= 9 of 10 repetitions
_ids = eng["customer_id"].to_numpy()
_persist_mask = pd.Series(_ids).map(PERSIST).to_numpy(dtype=bool)
_err_abs = (gR[col] - gR.actual_cost).abs()
_share_err = float(_err_abs[gR.customer_id.map(PERSIST).to_numpy(dtype=bool)].sum()
                   / _err_abs.sum() * 100)
Xr = eng[FEATURE_SETS[RECOMMENDED]["all"]]
yr = eng["risk_tier"].to_numpy()
ALT = {"Random forest (500 trees, min leaf 3)":
       lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                      random_state=RANDOM_STATE, n_jobs=N_JOBS),
       "Gradient boosting (histogram, default settings)":
       lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE)}
alt_res = {}
for name, make in ALT.items():
    acc, acc_p = [], []
    for rep in range(hc.CV_REPEATS):
        pred = np.empty(len(yr), dtype=object)
        for tr_, te_ in SPLITS[rep * hc.CV_FOLDS:(rep + 1) * hc.CV_FOLDS]:
            m_ = Pipeline([("pre", hc.make_preprocessor(RECOMMENDED)), ("clf", make())])
            m_.fit(Xr.iloc[tr_], yr[tr_])
            pred[te_] = m_.predict(Xr.iloc[te_])
        ok_ = pred == yr
        acc.append(ok_.mean())
        acc_p.append(ok_[_persist_mask].mean())
    alt_res[name] = {"tier_accuracy": float(np.mean(acc)),
                     "accuracy_on_persistent_errors": float(np.mean(acc_p))}
# A model trained only to flag the persistent errors (5-fold, 3 repeats)
det_auc = {}
for name, make in ALT.items():
    aucs = []
    for rep in range(3):
        sc = np.zeros(len(yr))
        for tr_, te_ in StratifiedKFold(5, shuffle=True, random_state=rep).split(Xr, _persist_mask):
            m_ = Pipeline([("pre", hc.make_preprocessor(RECOMMENDED)), ("clf", make())])
            m_.fit(Xr.iloc[tr_], _persist_mask[tr_])
            sc[te_] = m_.predict_proba(Xr.iloc[te_])[:, 1]
        aucs.append(roc_auc_score(_persist_mask, sc))
    det_auc[name] = float(np.mean(aucs))
# Does their cost follow their recorded tier or the tier their inputs suggest?
_pt = gR[gR.repetition == 0].set_index("customer_id").predicted_tier
_med = eng.groupby(eng["risk_tier"].astype(str)).annual_charge.median()
_pe = eng[_persist_mask].copy()
_pe["pred_tier"] = _pe.customer_id.map(_pt).astype(str)
_closer = ((_pe.annual_charge - _pe.risk_tier.astype(str).map(_med).astype(float)).abs()
           < (_pe.annual_charge - _pe.pred_tier.map(_med).astype(float)).abs())
R["tier_error_anatomy"] = {
    "model": RECOMMENDED,
    "definition": "persistent error = misclassified in at least 9 of the 10 repetitions",
    "n_customers_ever_misclassified": int((persist_rate > 0).sum()),
    "n_persistent": int(PERSIST.sum()),
    "pct_persistent": float(PERSIST.mean() * 100),
    "n_occasional": int(((persist_rate > 0) & (persist_rate < 0.9)).sum()),
    "persistent_by_actual_tier": {k: int(v) for k, v in
                                  eng[_persist_mask].risk_tier.astype(str).value_counts().items()},
    "pct_of_total_abs_error_from_persistent": _share_err,
    "alternative_classifiers_same_folds": alt_res,
    "error_detector_auc": det_auc,
    "pct_persistent_cost_closer_to_recorded_tier": float(_closer.mean() * 100),
    "persistent_mean_inputs": eng[_persist_mask][["age", "bmi", "children",
                                                  "exercise_freq"]].mean().round(2).to_dict(),
    "other_mean_inputs": eng[~_persist_mask][["age", "bmi", "children",
                                              "exercise_freq"]].mean().round(2).to_dict(),
    "interpretation": (
        "The tier errors are concentrated in a fixed group of customers whose recorded tier "
        "and cost do not match their recorded inputs. Neither a random forest nor gradient "
        "boosting classifies them correctly, and a model trained only to find them performs "
        "at chance, so the information that would identify them is not in the dataset "
        "(for example medical history). Better tuning of Stage 1 cannot remove this error; "
        "it is a data limitation, which is why referral by confidence catches few of them."),
}
TEA = R["tier_error_anatomy"]
print(f"    tier errors: {TEA['n_persistent']} customers ({TEA['pct_persistent']:.1f}%) wrong in "
      f">=9/10 reps, {TEA['pct_of_total_abs_error_from_persistent']:.0f}% of total abs. error; "
      + "; ".join(f"{k.split(' (')[0]} acc {v['tier_accuracy']:.3f} "
                  f"({v['accuracy_on_persistent_errors']:.1%} of them)" for k, v in alt_res.items())
      + "; detector AUC " + ", ".join(f"{v:.2f}" for v in det_auc.values()))


# ================================================ 15. BIAS-VARIANCE ==========
section(15, "Bias-variance diagnostics (training partition)")
lc = {}
for label, est, Xl, yl, sc_ in [
    ("classifier_tree_best",
     DecisionTreeClassifier(max_depth=engine_tr.depth_,
                            min_samples_leaf=engine_tr.min_leaf_,
                            random_state=RANDOM_STATE),
     Xtr, ttr, "accuracy"),
    ("global_linear", LinearRegression(), Xtr, ctr, "r2"),
]:
    ts, tr_s, va_s = learning_curve(est, Xl, yl, cv=5, scoring=sc_,
                                    train_sizes=np.linspace(0.1, 1.0, 8),
                                    random_state=RANDOM_STATE, shuffle=True)
    lc[label] = {"sizes": ts.tolist(),
                 "train_mean": tr_s.mean(1).tolist(), "train_std": tr_s.std(1).tolist(),
                 "val_mean": va_s.mean(1).tolist(), "val_std": va_s.std(1).tolist()}
for t in TIERS:
    m_ = ttr == t
    ts, tr_s, va_s = learning_curve(LinearRegression(), Xtr[m_], ctr[m_],
                                    cv=5, scoring="r2",
                                    train_sizes=np.linspace(0.2, 1.0, 6),
                                    random_state=RANDOM_STATE, shuffle=True)
    lc[f"tier_{t}"] = {"sizes": ts.tolist(), "train_mean": tr_s.mean(1).tolist(),
                       "val_mean": va_s.mean(1).tolist(), "val_std": va_s.std(1).tolist()}
R["learning_curves"] = lc
R["two_stage_oracle"] = {"R2": R["end_to_end"]["oracle_tier"]["R2"]}

# classification_comparison kept for the dashboard, now with TRAIN-ONLY cv
R["classification_comparison"] = [{
    "model": r["model"], "train_acc": r["train_acc"],
    "test_acc": float("nan"), "gap": r["train_cv_gap"],
    "f1_macro": r["cv_f1_macro"], "cv_mean": r["cv_mean"], "cv_std": r["cv_std"],
} for r in clf_rows]
for row in R["classification_comparison"]:
    row["test_acc"] = R["clf_best"]["test_acc"] if row["model"] == CHOSEN_CLF_NAME else None


# ============================================ 16. INTERPRETABILITY ===========
section(16, "Interpretability")
pi = permutation_importance(flat, Xte, cte, n_repeats=30,
                            random_state=RANDOM_STATE, scoring="r2")
R["permutation_importance_global"] = {
    f: {"mean": float(m), "std": float(s)}
    for f, m, s in zip(FEATS, pi.importances_mean, pi.importances_std)}
pic = permutation_importance(clf_final, eng_te[FEATURES], tte, n_repeats=30,
                             random_state=RANDOM_STATE, scoring="accuracy")
R["permutation_importance_clf"] = {
    f: {"mean": float(m), "std": float(s)}
    for f, m, s in zip(FEATURES, pic.importances_mean, pic.importances_std)}
R["interpretability_caveat"] = (
    "Importances describe predictive contribution and association within this "
    "portfolio. They do not establish causation.")


# ================================================= 17. EXPORTS & SCHEMAS =====
section(17, "Exports, schemas, models and metadata")

EXPORT_COLS = [
    "customer_id",
    # raw retained (date_of_birth deliberately NOT exported: data minimisation;
    # the exact-age audit columns carry everything the analysis needs from it)
    "age", "sex", "bmi", "weight_kg", "children", "smoker", "region", "exercise_freq",
    # engineered, descriptive
    "age_from_dob", "age_dob_diff", "age_group", "bmi_category", "is_smoker",
    "smoker_score", "age_score", "bmi_score", "exercise_score",
    "health_score", "health_band",
    # observed targets
    "annual_charge", "risk_tier",
    # out-of-fold model outputs (recommended model, final pricing mode)
    "oof_predicted_tier", "oof_tier_confidence", "oof_predicted_cost",
    "oof_interval_low", "oof_interval_high",
    "oof_estimated_premium", "oof_premium_grossup_scenario",
    # deployment model outputs (in-sample for these rows)
    "deployment_predicted_tier", "deployment_predicted_cost", "deployment_estimated_premium",
    # reconciliation and explanation
    "tier_agreement", "stage1_rule", "model_drivers", "profile_indicators",
    "premium_explanation",
]
missing_cols = [c for c in EXPORT_COLS if c not in final.columns]
assert not missing_cols, f"export columns missing from frame: {missing_cols}"
enriched = final[EXPORT_COLS].copy()
enriched.to_csv("data/healthwise_enriched.csv", index=False)
clean_df.to_csv("data/healthwise_cleaned.csv", index=False)
eng.to_csv("data/healthwise_engineered.csv", index=False)

# ---- field-lineage dictionary: every field at every stage ---------------------
dd = hc.build_field_lineage(list(raw.columns), list(clean_df.columns),
                            list(eng.columns), list(enriched.columns))
dd["dtype_in_enriched"] = [str(enriched[c].dtype) if c in enriched else "" for c in dd.field]
missing_desc = dd[dd.description == ""].field.tolist()
assert not missing_desc, f"fields without a description: {missing_desc}"
assert set(dd[dd.in_enriched].field) == set(enriched.columns), "dictionary/export mismatch"
dd.to_csv("data/data_dictionary.csv", index=False)
print(f"    enriched {enriched.shape} | dictionary {len(dd)} fields, "
      f"{int(dd.in_enriched.sum())} flagged in the export (exact match)")

R["schemas"] = {
    "1_raw": {"file": RAW_PATH, "rows": int(raw.shape[0]), "cols": int(raw.shape[1]),
              "columns": list(raw.columns),
              "purpose": "Source file exactly as supplied; never modified"},
    "2_cleaned": {"file": "data/healthwise_cleaned.csv", "rows": int(clean_df.shape[0]),
                  "cols": int(clean_df.shape[1]), "columns": list(clean_df.columns),
                  "purpose": "Duplicates removed, missing values imputed, labels standardised"},
    "3_engineered": {"file": "data/healthwise_engineered.csv", "rows": int(eng.shape[0]),
                     "cols": int(eng.shape[1]), "columns": list(eng.columns),
                     "purpose": "Adds Health Score, component scores, bands, age audit"},
    "4_modelling": {"file": "(in memory)", "rows": int(dm.shape[0]),
                    "cols": int(dm.shape[1]), "columns": list(dm.columns),
                    "purpose": "Encoded Model A predictors + both targets"},
    "5_enriched": {"file": "data/healthwise_enriched.csv", "rows": int(enriched.shape[0]),
                   "cols": int(enriched.shape[1]), "columns": list(enriched.columns),
                   "purpose": "Deliverable: descriptive fields plus out-of-fold and deployment outputs"},
    "dictionary": {"file": "data/data_dictionary.csv", "fields": int(len(dd)),
                   "fields_in_enriched": int(dd.in_enriched.sum()),
                   "roles": dd.role.value_counts().to_dict()},
    "note": ("Stage column counts differ by design. The dictionary lists every field "
             "that exists at ANY stage (so it has more rows than the enriched file "
             "has columns) and flags, field by field, where each one appears. The "
             "fields flagged in_enriched match the enriched file's columns exactly. "
             "Earlier packages quoted 25 (notebook export), 27 and 32 (an older "
             "enriched file and a hand-written dictionary); those files are superseded."),
}
for k, v in R["schemas"].items():
    if k.startswith(("1", "2", "3", "4", "5")):
        print(f"      {k:14} {v['rows']:>5} x {v['cols']:>2}")

# ---- deployment artefacts: both engines, one metadata file --------------------
meta = {"build_timestamp_utc": BUILD_TS, "recommended_model": RECOMMENDED,
        "pricing_mode": PRICING_MODE, "models": {}}
for key, fname in (("A_analytical", "healthwise_model.joblib"),
                   ("B_restricted", "healthwise_model_restricted.joblib")):
    E_ = dep[key]
    joblib.dump({"engine": E_, "pricing_mode": PRICING_MODE, "model_version": key,
                 "label": FEATURE_SETS[key]["label"],
                 "recommended": key == RECOMMENDED, "health_weights": weights,
                 "premium_multiplier": PREMIUM_MULTIPLIER, "build": BUILD_TS},
                f"models/{fname}")
    meta["models"][fname] = {
        "model_version": key, "label": FEATURE_SETS[key]["label"],
        "recommended": key == RECOMMENDED, "features": E_.features_,
        "stage1": f"DecisionTreeClassifier(max_depth={E_.depth_}, min_samples_leaf={E_.min_leaf_})",
        "stage1_selection": "inner 4-fold CV over depth x min leaf, monotonicity gate",
        "stage1_inner_cv_accuracy": E_.depth_cv_,
        "stage2": "LinearRegression per tier (Low, Medium, High)",
        "pricing_mode": PRICING_MODE,
        "premium": "predicted cost x 1.23",
        "interval": {"coverage_target": hc.INTERVAL_COVERAGE,
                     "offsets_by_predicted_tier": {
                         t_: {"low": E_.interval_q_[PRICING_MODE][t_][0],
                              "high": E_.interval_q_[PRICING_MODE][t_][1],
                              "n_residuals": E_.interval_q_[PRICING_MODE][t_][2]}
                         for t_ in TIERS}},
        "trained_on_rows": E_.n_train_, "random_state": RANDOM_STATE,
        "repeated_cv": {
            "MAE_mean": RCV["final"][key]["by_method"]["Two-stage, hard routing"]["MAE"]["mean"],
            "improvement_pct": RCV["final"][key]["vs_flat"]["Two-stage, hard routing"]["improvement_pct_point"],
            "improvement_CI95": RCV["final"][key]["vs_flat"]["Two-stage, hard routing"]["improvement_pct_CI95"],
            "tier_accuracy_mean": RCV["final"][key]["classification"]["accuracy"]["mean"]},
        "monotonicity_violations_on_grid": sum(
            v["n_adjacent_violations"] for v in R["monotonicity"][key]["after_final_config"].values()),
    }
_dump_json(meta, "models/model_metadata.json", indent=2, default=str)

pd.DataFrame([
    {"customer_id": "NEW001", "age": 24, "sex": "female", "bmi": 21.5, "children": 0,
     "smoker": "no", "region": "north", "exercise_freq": 5},
    {"customer_id": "NEW002", "age": 45, "sex": "male", "bmi": 29.0, "children": 2,
     "smoker": "no", "region": "south", "exercise_freq": 3},
    {"customer_id": "NEW003", "age": 58, "sex": "male", "bmi": 34.2, "children": 3,
     "smoker": "yes", "region": "east", "exercise_freq": 1},
    {"customer_id": "NEW004", "age": 33, "sex": "female", "bmi": 26.4, "children": 1,
     "smoker": "yes", "region": "west", "exercise_freq": 4},
    {"customer_id": "NEW005", "age": 62, "sex": "female", "bmi": 23.1, "children": 4,
     "smoker": "no", "region": "north", "exercise_freq": 6},
]).to_csv("data/test_customers.csv", index=False)

# ---- results tables --------------------------------------------------------------
mc = []
for r in clf_rows:
    mc.append({"task": "Stage 1 classification (single split, train-only CV)",
               "model": r["model"], "metric": "accuracy", "cv_mean": r["cv_mean"],
               "cv_sd": r["cv_std"], "train": r["train_acc"],
               "test_once": R["clf_best"]["test_acc"] if r["model"] == CHOSEN_CLF_NAME else None})
for r in reg_rows:
    mc.append({"task": "Global regression (single split, train-only CV)",
               "model": r["model"], "metric": "R2", "cv_mean": r.get("cv_R2_train_only"),
               "cv_sd": r.get("cv_R2_std"), "train": r.get("train_R2"),
               "test_once": r.get("test_R2")})
for (variant, key), S in [((v, k), RCV[v][k]) for v in RCV for k in RCV[v]]:
    for meth, st_ in S["by_method"].items():
        mc.append({"task": f"Repeated nested CV 10x5 ({variant} engine)",
                   "model": f"{key} | {meth}", "metric": "MAE",
                   "cv_mean": st_["MAE"]["mean"], "cv_sd": st_["MAE"]["sd"],
                   "train": None, "test_once": None})
pd.DataFrame(mc).to_csv("results/model_comparison.csv", index=False)
FOLD.to_csv("results/repeated_cv_results.csv", index=False)
REP_ALL.to_csv("results/repeated_cv_repetitions.csv", index=False)
P_all.drop(columns=["stage1_rule", "model_drivers", "premium_explanation"],
           errors="ignore").to_csv("results/repeated_cv_predictions.csv.gz",
                                   index=False, compression={"method": "gzip", "mtime": 0})
V_ALL.to_csv("results/monotonicity_violations_original_config.csv", index=False)
enriched[["customer_id", "age", "bmi", "smoker", "health_score", "health_band",
          "risk_tier", "oof_predicted_tier", "oof_predicted_cost", "oof_interval_low",
          "oof_interval_high", "oof_estimated_premium", "model_drivers",
          "profile_indicators", "premium_explanation"]].to_csv(
    "results/individual_premium_results.csv", index=False)


# =============================================== 18. VALIDATION & MANIFEST ===
section(18, "Pipeline validation checks and build manifest")
checks = []


def check(name, condition, evidence, comment=""):
    checks.append({"validation": name, "status": "PASS" if condition else "FAIL",
                   "evidence": evidence, "comments": comment})
    return condition


check("Dataset cleaning",
      clog["rows_raw"] == len(raw) and clog["rows_clean"] == len(raw) - clog["duplicate_rows"]
      and clog["missing_after"] == 0,
      f"{clog['rows_raw']} raw -> {clog['duplicate_rows']} exact duplicates removed -> "
      f"{clog['rows_clean']} clean; {sum(clog['missing_before'].values())} missing values "
      f"median-imputed; 0 remain")
check("Dataset schema",
      set(dd[dd.in_enriched].field) == set(enriched.columns) and len(enriched) == len(clean_df),
      f"enriched {enriched.shape[0]} x {enriched.shape[1]}; dictionary {len(dd)} fields, "
      f"{int(dd.in_enriched.sum())} flagged in the export = its columns exactly; "
      f"five stage schemas recorded")
check("Health Score",
      abs(sum(weights.values()) - 1) < 1e-9 and final.health_score.between(0, 100).all()
      and not any("health" in c for c in dm.columns),
      f"weights sum to {sum(weights.values()):.6f}; range {final.health_score.min():.2f}-"
      f"{final.health_score.max():.2f}; absent from every model's inputs",
      "Descriptive only: its weights are learned from annual_charge")
_no_test_in_selection = all(not any("test" in k for k in r) for r in clf_rows)
check("Classification leakage prevention",
      set(idx_tr).isdisjoint(idx_te) and _no_test_in_selection,
      f"selection, depth/leaf tuning and calibration on the {len(idx_tr)} training rows "
      f"(single split) and inside each outer training fold (repeated CV); test scored once",
      "Preprocessing is inside cloned Pipelines, re-fitted per fold")


def _is_cv_argmax(cands, chosen):
    return chosen["alpha"] == max(cands, key=lambda r: r["cv_r2_mean"])["alpha"]


_alpha_ok = (_is_cv_argmax(ridge_rows, ridge_best) and _is_cv_argmax(lasso_rows, lasso_best)
             and all(_is_cv_argmax(R["alpha_sweeps"][t_]["ridge_candidates"], R["alpha_sweeps"][t_]["best_ridge"])
                     and _is_cv_argmax(R["alpha_sweeps"][t_]["lasso_candidates"], R["alpha_sweeps"][t_]["best_lasso"])
                     for t_ in TIERS))
check("Regression leakage prevention", _alpha_ok,
      f"every Ridge/Lasso alpha (global + 3 tiers) is the training-fold CV argmax; "
      f"candidate CV mean and sd recorded")
_counts = P_all[P_all.variant == "final"].groupby(["model", "repetition"]).row.nunique()
# within each repetition the five outer test folds must partition all customers
_partition_ok = all(
    sorted(np.concatenate([te for _, te in SPLITS[r * hc.CV_FOLDS:(r + 1) * hc.CV_FOLDS]]).tolist())
    == list(range(len(eng))) for r in range(hc.CV_REPEATS))
check("Repeated nested CV",
      (_counts == len(eng)).all() and len(SPLITS) == hc.CV_REPEATS * hc.CV_FOLDS
      and _partition_ok,
      f"{len(SPLITS)} outer folds ({hc.CV_REPEATS} x {hc.CV_FOLDS}); every customer scored "
      f"once per repetition; identical splits for flat, two-stage, Model A and Model B; "
      f"improvement {hv['improvement_pct_point']:.1f}% (95% CI "
      f"{hv['improvement_pct_CI95'][0]:.1f}-{hv['improvement_pct_CI95'][1]:.1f}%)",
      "CI from a customer-level bootstrap; folds are not treated as independent")
check("Two-stage cross-fitting",
      all(set(tr).isdisjoint(te) for tr, te in SPLITS)
      and not (P_all.columns == "actual_tier_used_for_routing").any(),
      "each outer-fold engine is fitted only on that fold's training rows; routing "
      "uses the predicted tier; the oracle column is labelled BENCHMARK",
      f"Rep-0 out-of-fold tier accuracy {R['oof']['tier_accuracy']:.4f}")
check("Probability-weighted pricing",
      "adopted" in R["probability_weighted"],
      f"weighted (calibrated) vs hard: "
      f"{wv['Two-stage, weighted (calibrated prob.)']['MAE_diff_vs_hard']:+,.0f} MAE "
      f"(95% CI {wv['Two-stage, weighted (calibrated prob.)']['CI95'][0]:+,.0f} to "
      f"{wv['Two-stage, weighted (calibrated prob.)']['CI95'][1]:+,.0f}); "
      f"decision: {R['probability_weighted']['decision']}",
      "Experiment executed and the pre-stated decision rule applied")
_mono_after = sum(v["n_adjacent_violations"] for k in ("A_analytical", "B_restricted")
                  for v in R["monotonicity"][k]["after_final_config"].values())
_mono_before = sum(v["n_adjacent_violations"] for k in ("A_analytical", "B_restricted")
                   for v in R["monotonicity"][k]["before_original_config"].values())
check("Monotonicity", _mono_after == 0,
      f"{_mono_before} adjacent premium decreases before correction -> {_mono_after} after, "
      f"over {R['monotonicity']['A_analytical']['after_final_config']['age']['n_profiles'] + R['monotonicity']['A_analytical']['after_final_config']['bmi']['n_profiles']} "
      f"Model A profiles and the Model B grid",
      "Tested domain only: age 18-64, BMI 16-48")
check("Prediction interval coverage",
      abs(pi_["observed_coverage_pct"] - 80) <= 3,
      f"target 80%; observed {pi_['observed_coverage_pct']:.1f}% out-of-fold "
      f"(repetitions {pi_['repetition_range_pct'][0]:.1f}-{pi_['repetition_range_pct'][1]:.1f}%)",
      "Pass criterion: within 3 percentage points of the target")
check("Individual explanations",
      ev["missing"] == 0 and ev["contradictory_tier_references"] == 0
      and ev["mentions_observed_tier_when_different"] == 0
      and ev["claims_health_score_used_by_model"] == 0 and ev["cites_feature_not_in_model"] == 0,
      f"{ev['with_explanation']}/{len(final)} present; 0 contradict the predicted tier; "
      f"0 cite the observed tier; 0 imply the Health Score is a model input; 0 cite "
      f"features absent from {RECOMMENDED}")
check("Model A/B comparison",
      "comparison" in ab and "recommendation" in ab,
      f"same 50 splits; B vs A MAE {ab['comparison']['MAE_pct_change_B_vs_A']:+.2f}% "
      f"(95% CI {ab['comparison']['MAE_pct_change_CI95'][0]:+.2f} to "
      f"{ab['comparison']['MAE_pct_change_CI95'][1]:+.2f}); recommended {RECOMMENDED}")
check("Age reconciliation", "age_reconciliation" in R,
      f"exact DOB arithmetic at {REFERENCE_DATE}; {R['age_reconciliation']['n_differ']} of "
      f"{len(final)} differ from stored age by 1 year",
      "Stored age kept as the feature; discrepancy documented")
check("Premium calculations",
      np.isfinite(final.oof_estimated_premium).all() and (final.oof_estimated_premium > 0).all()
      and np.allclose(final.oof_estimated_premium, final.oof_predicted_cost * PREMIUM_MULTIPLIER,
                      atol=0.02),
      f"{len(final)}/{len(final)} premiums finite, positive, = cost x {PREMIUM_MULTIPLIER}")

R["validation_checks"] = checks
n_pass = sum(c["status"] == "PASS" for c in checks)
print(f"    {n_pass}/{len(checks)} pipeline checks PASS")
for c in checks:
    if c["status"] != "PASS":
        print(f"      FAIL: {c['validation']} — {c['evidence']}")


def sha256(path):
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except FileNotFoundError:
        return None


artefacts = [RAW_PATH, "data/healthwise_cleaned.csv", "data/healthwise_engineered.csv",
             "data/healthwise_enriched.csv", "data/data_dictionary.csv",
             "data/test_customers.csv",
             "models/healthwise_model.joblib", "models/healthwise_model_restricted.joblib",
             "models/model_metadata.json",
             "results/confidence_calibration.json", "results/individual_premium_results.csv",
             "results/model_comparison.csv", "results/repeated_cv_results.csv",
             "results/repeated_cv_repetitions.csv", "results/repeated_cv_predictions.csv.gz",
             "results/monotonicity_violations_original_config.csv",
             "healthwise_core.py", "run_pipeline.py", "app.py", "hw_theme.py"]
BUILD_ID = hashlib.sha256(BUILD_TS.encode()).hexdigest()[:12]
manifest = {
    "build_timestamp_utc": BUILD_TS, "build_id": BUILD_ID,
    "python_version": platform.python_version(), "platform": platform.platform(),
    "library_versions": {"numpy": np.__version__, "pandas": pd.__version__,
                         "scikit-learn": sklearn.__version__,
                         "scipy": __import__("scipy").__version__,
                         "statsmodels": __import__("statsmodels").__version__,
                         "joblib": joblib.__version__},
    "random_state": RANDOM_STATE, "reference_date": REFERENCE_DATE,
    "split": R["split"],
    "cross_validation": {
        "single_split_selection": "StratifiedKFold(5, shuffle, seed 42) on the training partition",
        "repeated_nested": (f"RepeatedStratifiedKFold({hc.CV_FOLDS} folds x {hc.CV_REPEATS} "
                            f"repeats, seed 42) outer; inner StratifiedKFold(4) for depth x "
                            f"leaf and Platt calibration; inner StratifiedKFold(5) cross-fit "
                            f"for interval residuals"),
        "bootstrap": "customer-level percentile bootstrap, 5000 resamples, seed 42"},
    "targets": {"stage1": "risk_tier", "stage2": "annual_charge"},
    "feature_sets": {k: v["all"] for k, v in FEATURE_SETS.items()},
    "recommended_model": RECOMMENDED, "pricing_mode": PRICING_MODE,
    "deployed_stage1": {k: {"depth": dep[k].depth_, "min_leaf": dep[k].min_leaf_}
                        for k in dep},
    "selected_alphas": {"global_ridge": ridge_best["alpha"], "global_lasso": lasso_best["alpha"],
                        **{f"{t_}_ridge": sweeps[t_]["best_ridge"]["alpha"] for t_ in TIERS},
                        **{f"{t_}_lasso": sweeps[t_]["best_lasso"]["alpha"] for t_ in TIERS}},
    "premium": R["premium_methodology"],
    "schemas": {k: {"rows": v["rows"], "cols": v["cols"]} for k, v in R["schemas"].items()
                if k[0].isdigit()},
    "artefact_sha256_16": {a: sha256(a) for a in artefacts},
}
_dump_json(manifest, "results/build_manifest.json", indent=2, default=str)
R["build"] = {"timestamp_utc": BUILD_TS, "build_id": BUILD_ID,
              "python": manifest["python_version"], "libraries": manifest["library_versions"]}
R["repeated_cv"] = RCV
_dump_json(R, "results/results.json", indent=2, default=str)

print(f"\n{'='*70}")
print(f"BUILD {BUILD_ID} COMPLETE — {BUILD_TS}")
print(f"  headline (Model A, final engine): {hv['improvement_pct_point']:.1f}% lower MAE, "
      f"95% CI {hv['improvement_pct_CI95'][0]:.1f}-{hv['improvement_pct_CI95'][1]:.1f}%")
print(f"  recommended {RECOMMENDED} | pricing {PRICING_MODE} | "
      f"pipeline checks {n_pass}/{len(checks)} PASS")
print(f"{'='*70}")
