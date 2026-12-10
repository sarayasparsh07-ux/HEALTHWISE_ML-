"""
================================================================================
HEALTHWISE INSURANCE - SMART PREMIUM ENGINE
Core analysis library: cleaning, feature engineering, Health Score,
two-stage model, and premium calculation.
================================================================================
Author : Sparsh Saraya
Course : Machine Learning - MAIB
Purpose: Single source of truth for the notebook, the Streamlit dashboard and
         the written report, so that every deliverable reports IDENTICAL numbers.
================================================================================
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# ------------------------------------------------------------------ CONFIG ---
RANDOM_STATE = 42
TEST_SIZE = 0.20
TIERS = ["Low", "Medium", "High"]

# Stage-1 tree depth used for the single-split analysis and as the default.
# NOT the lab template's 5: on the training partition, 5-fold CV accuracy peaks
# at depth 4 (0.9167 +/- 0.0228 vs 0.9042 at depth 5). In repeated nested CV the
# depth is re-selected inside every outer training fold from DEPTH_GRID.
CLF_DEPTH = 4
DEPTH_GRID = [2, 3, 4, 5, 6, 8]
# Minimum leaf size, tuned jointly with depth. A depth-4 tree with 1-row leaves
# learned a spurious split (5 Medium-tier smokers with BMI > 36.2) that sent
# older smokers with BMI above 36.2 DOWN from High to Medium - a $38,700 premium
# drop for a 0.5-point BMI increase. Leaves of >= 5 customers remove it.
LEAF_GRID = [1, 5, 10, 20]

# Fixed reference date for every age calculation, so the pipeline is
# reproducible: re-running it next year must not silently change anyone's age.
# Mid-policy-year is used because the stored `age` column equals
# (2026 - birth_year) for all 1,200 rows - the "year difference" convention,
# which is exact only on or after the person's birthday. Measuring against the
# midpoint of the year shows the true size of that convention's effect; against
# 31 December it would trivially agree, and against 1 January it would trivially
# disagree, neither of which is informative.
REFERENCE_DATE = "2026-06-30"   # mid policy year

# Columns dropped as IRRELEVANT (no plausible causal link to medical cost)
IRRELEVANT = ["favorite_color", "zodiac_sign", "lucky_number",
              "preferred_contact", "marketing_opt_in"]
# Columns dropped as REDUNDANT (duplicate information already present)
REDUNDANT = ["weight_kg", "date_of_birth"]
IDENTIFIER = ["customer_id"]

# MODEL A ("analytical") - every predictor the feature audit retained, including
# the two demographic fields. This is the assignment's primary model.
NUM_FEATURES = ["age", "bmi", "children", "exercise_freq"]
CAT_FEATURES = ["sex", "smoker", "region"]
FEATURES = NUM_FEATURES + CAT_FEATURES

# MODEL B ("restricted") - sex and region removed. Built so the cost of excluding
# them can be MEASURED rather than asserted. Excluding two demographic fields
# does not by itself make a model fair: age and smoking still produce
# group-level differences, and both remain in Model B.
NUM_FEATURES_RESTRICTED = ["age", "bmi", "children", "exercise_freq"]
CAT_FEATURES_RESTRICTED = ["smoker"]
FEATURES_RESTRICTED = NUM_FEATURES_RESTRICTED + CAT_FEATURES_RESTRICTED

FEATURE_SETS = {
    "A_analytical": {"num": NUM_FEATURES, "cat": CAT_FEATURES, "all": FEATURES,
                     "label": "Model A - analytical (includes sex, region)"},
    "B_restricted": {"num": NUM_FEATURES_RESTRICTED, "cat": CAT_FEATURES_RESTRICTED,
                     "all": FEATURES_RESTRICTED,
                     "label": "Model B - restricted (sex and region removed)"},
}


# ============================================================== 1. LOADING ===
def load_raw(path="healthwise.csv"):
    """RAW layer - untouched copy of the source file."""
    return pd.read_csv(path)


# ============================================================= 2. CLEANING ===
def clean(df_raw):
    """
    CLEANED layer.

    Returns (df_clean, cleaning_log).
    Decisions:
      * exact duplicate rows removed (they are true re-exports, not twins)
      * bmi / exercise_freq imputed with the MEDIAN (robust to the right skew
        of bmi; exercise_freq is a bounded 0-7 count so the median stays in range)
      * categorical labels stripped + case-normalised defensively
    """
    log = {}
    df = df_raw.copy()
    log["rows_raw"] = len(df)
    log["cols_raw"] = df.shape[1]

    # --- 2.1 duplicates ---------------------------------------------------
    log["duplicate_rows"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log["rows_after_dedup"] = len(df)

    # --- 2.2 categorical standardisation (defensive) ----------------------
    for c in ["sex", "smoker", "region", "favorite_color",
              "preferred_contact", "marketing_opt_in"]:
        df[c] = df[c].astype(str).str.strip().str.lower()
    df["zodiac_sign"] = df["zodiac_sign"].astype(str).str.strip().str.title()
    df["risk_tier"] = df["risk_tier"].astype(str).str.strip().str.title()

    # --- 2.3 missing values ----------------------------------------------
    miss = df.isna().sum()
    log["missing_before"] = {k: int(v) for k, v in miss.items() if v > 0}
    log["bmi_median"] = float(df["bmi"].median())
    log["exercise_median"] = float(df["exercise_freq"].median())
    df["bmi"] = df["bmi"].fillna(log["bmi_median"])
    df["exercise_freq"] = df["exercise_freq"].fillna(log["exercise_median"])
    log["missing_after"] = int(df.isna().sum().sum())

    # --- 2.4 invalid-value audit (report only, nothing silently altered) ---
    log["invalid"] = {
        "age_out_of_range": int(((df.age < 18) | (df.age > 120)).sum()),
        "bmi_impossible": int(((df.bmi < 10) | (df.bmi > 70)).sum()),
        "negative_charge": int((df.annual_charge <= 0).sum()),
        "exercise_out_of_range": int(((df.exercise_freq < 0) |
                                      (df.exercise_freq > 7)).sum()),
        "children_negative": int((df.children < 0).sum()),
    }

    # --- 2.5 outlier audit (IQR) - flagged, NOT deleted -------------------
    log["outliers_iqr"] = {}
    for c in ["age", "bmi", "children", "exercise_freq", "annual_charge"]:
        q1, q3 = df[c].quantile([.25, .75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        log["outliers_iqr"][c] = int(((df[c] < lo) | (df[c] > hi)).sum())

    log["rows_clean"] = len(df)
    return df, log


# =================================================== 3. HEALTH SCORE ==========
def _score_smoker(smoker):
    """100 = non-smoker (healthiest), 0 = smoker."""
    s = pd.Series(smoker).astype(str).str.lower()
    return np.where(s == "yes", 0.0, 100.0)


def _score_age(age):
    """
    100 at the youngest observed adult age (18), 0 at the oldest (64).
    Linear: ageing is a gradual, monotonic driver of medical cost.
    """
    a = np.asarray(age, dtype=float)
    return np.clip(100.0 * (64.0 - a) / (64.0 - 18.0), 0, 100)


def _score_bmi(bmi):
    """
    Clinical anchoring, not statistical anchoring.
    100 inside the WHO healthy band (18.5-24.9); penalty grows outside it.
    Overweight side penalised 4.5 pts per BMI unit, underweight 8.0 pts per unit
    (underweight deteriorates faster clinically over a much narrower range).
    """
    b = np.asarray(bmi, dtype=float)
    penalty = np.where(b < 18.5, (18.5 - b) * 8.0,
                       np.where(b <= 24.9, 0.0, (b - 24.9) * 4.5))
    return np.clip(100.0 - penalty, 0, 100)


def _score_exercise(freq):
    """100 at 7 workouts/week, 0 at none. Linear over the stated 0-7 range."""
    f = np.asarray(freq, dtype=float)
    return np.clip(100.0 * f / 7.0, 0, 100)


METRIC_SCORERS = {
    "smoker": _score_smoker,
    "age": _score_age,
    "bmi": _score_bmi,
    "exercise_freq": _score_exercise,
}


def derive_health_weights(df_clean, random_state=RANDOM_STATE):
    """
    Data-driven weights, learned on the TRAINING SPLIT ONLY (no leakage).

    Method: fit a standardised linear regression of annual_charge on the four
    health metrics, take |standardised coefficient| as each metric's influence,
    and normalise so the weights sum to 1. This gives each metric a weight
    proportional to how much it actually moves cost in this portfolio, rather
    than an arbitrary analyst opinion.

    Returns (weights dict, diagnostics dict).
    """
    tmp = df_clean.copy()
    tmp["smoker_bin"] = (tmp["smoker"] == "yes").astype(int)
    cols = ["smoker_bin", "age", "bmi", "exercise_freq"]

    X_tr, _, y_tr, _ = train_test_split(
        tmp[cols], tmp["annual_charge"],
        test_size=TEST_SIZE, random_state=random_state)

    sc = StandardScaler().fit(X_tr)
    lr = LinearRegression().fit(sc.transform(X_tr), y_tr)

    infl = pd.Series(np.abs(lr.coef_), index=cols)
    w = (infl / infl.sum())
    weights = {
        "smoker": float(w["smoker_bin"]),
        "age": float(w["age"]),
        "bmi": float(w["bmi"]),
        "exercise_freq": float(w["exercise_freq"]),
    }
    diag = {
        "std_coefficients": dict(zip(cols, [float(c) for c in lr.coef_])),
        "abs_std_coefficients": {k: float(v) for k, v in infl.items()},
    }
    return weights, diag


def health_score(df, weights):
    """
    Health Score = SUM( Metric Score x Weight )   [the required formula]

    Convention: HIGHER Health Score = HEALTHIER (0 = worst, 100 = best).
    Returns (score Series, per-metric score DataFrame).
    """
    parts = pd.DataFrame(index=df.index)
    parts["smoker_score"] = _score_smoker(df["smoker"])
    parts["age_score"] = _score_age(df["age"])
    parts["bmi_score"] = _score_bmi(df["bmi"])
    parts["exercise_score"] = _score_exercise(df["exercise_freq"])

    score = (parts["smoker_score"] * weights["smoker"]
             + parts["age_score"] * weights["age"]
             + parts["bmi_score"] * weights["bmi"]
             + parts["exercise_score"] * weights["exercise_freq"])
    return score.round(2), parts.round(2)


def health_band(score):
    """Interpretable bands over the Health Score."""
    s = np.asarray(score, dtype=float)
    return pd.Categorical(
        np.select(
            [s >= 75, s >= 55, s >= 35],
            ["Excellent", "Good", "Fair"],
            default="Poor"),
        categories=["Poor", "Fair", "Good", "Excellent"], ordered=True)


def health_weight_scenarios(derived_weights):
    """
    The primary weighting plus two labelled alternatives, for sensitivity
    analysis. The primary scenario is the assignment-required, data-derived one;
    the alternatives exist to show how much the Health Score depends on that
    choice, NOT to replace it.
    """
    return {
        "primary_derived": dict(derived_weights),
        "equal_weight": {k: 0.25 for k in derived_weights},
        "domain_clinical": {"smoker": 0.40, "bmi": 0.25,
                            "age": 0.20, "exercise_freq": 0.15},
    }


# ============================================ 4. FEATURE ENGINEERING =========
def engineer(df_clean, weights):
    """
    FEATURE-ENGINEERED layer. Every derived column is documented here.

    NOTE ON LEAKAGE: health_score is used for SEGMENTATION, REPORTING and the
    customer-facing explanation layer only. It is deliberately NOT fed into the
    Stage-2 regressors, because its weights were themselves learned from
    annual_charge - using it as a predictor would be circular.
    """
    df = df_clean.copy()

    # age_from_dob: exact age at a FIXED, documented reference date.
    # The earlier implementation used (REFERENCE_YEAR - birth_year), which
    # ignores whether the birthday has already passed and therefore overstates
    # age by one year for anyone born later in the calendar year. The exact
    # calculation below is used instead; `age_dob_diff` records how far the
    # stored `age` column sits from it, so the discrepancy is quantified and
    # documented rather than silently corrected in the source data.
    dob = pd.to_datetime(df["date_of_birth"])
    ref = pd.Timestamp(REFERENCE_DATE)
    had_birthday = ((dob.dt.month < ref.month)
                    | ((dob.dt.month == ref.month) & (dob.dt.day <= ref.day)))
    df["age_from_dob"] = (ref.year - dob.dt.year - (~had_birthday).astype(int))
    df["age_dob_diff"] = df["age"] - df["age_from_dob"]

    # Health Score + component scores
    hs, parts = health_score(df, weights)
    df["health_score"] = hs
    df = pd.concat([df, parts], axis=1)
    df["health_band"] = health_band(hs)

    # Interpretable bands used for grouped reporting in the dashboard
    df["age_group"] = pd.cut(df["age"], [17, 29, 39, 49, 64],
                             labels=["18-29", "30-39", "40-49", "50-64"])
    df["bmi_category"] = pd.cut(
        df["bmi"], [0, 18.5, 25, 30, 100],
        labels=["Underweight", "Normal", "Overweight", "Obese"], right=False)
    df["is_smoker"] = (df["smoker"] == "yes").astype(int)

    df["risk_tier"] = pd.Categorical(df["risk_tier"], categories=TIERS,
                                     ordered=True)
    return df


def modeling_frame(df_eng):
    """
    MODELING layer: junk + redundant columns removed, categoricals encoded.
    Only genuine, available-at-quote-time predictors survive.
    """
    keep = FEATURES + ["annual_charge", "risk_tier"]
    dm = df_eng[keep].copy()
    dm = pd.get_dummies(dm, columns=CAT_FEATURES, drop_first=True)
    dm["risk_tier"] = dm["risk_tier"].astype(str)
    return dm


def encoded_feature_names(dm):
    return [c for c in dm.columns if c not in ("annual_charge", "risk_tier")]


# =================================================== 5. PREMIUM ENGINE =======
# PRICING BASIS (primary, used for every reported figure)
#
#   Premium = Predicted Claim Cost x (1 + expense loading + profit loading)
#
# Both percentages are treated as MARK-UPS ON PREDICTED CLAIM COST, not as
# shares of the gross premium. With 15% and 8% that gives x1.23.
#
# The alternative convention treats them as proportions OF GROSS PREMIUM:
#
#   Premium = Predicted Claim Cost / (1 - expense ratio - profit loading)
#
# which with the same percentages gives /0.77 = x1.2987 - about 5.6% higher.
# The cost-markup reading is the project's single primary methodology; the
# gross-up reading is computed alongside it as a labelled SENSITIVITY SCENARIO
# only, and never mixed into the headline numbers.
#
# These are academic estimated premiums. They are not commercially approved,
# actuarially certified or regulator-reviewed prices.
EXPENSE_RATIO = 0.15   # administration, claims handling, distribution
PROFIT_MARGIN = 0.08   # underwriting profit + solvency buffer
LOADING = EXPENSE_RATIO + PROFIT_MARGIN            # 0.23
PREMIUM_MULTIPLIER = 1.0 + LOADING                 # 1.23  (primary)
PREMIUM_DIVISOR = 1.0 - LOADING                    # 0.77  (sensitivity)
CURRENCY = "USD"
ROUNDING_DP = 2        # premiums rounded to cents, never to a marketing figure


def premium_from_cost(cost, basis="cost_markup"):
    """
    Risk factors -> Health Score -> two-stage model -> expected cost -> premium.

    basis="cost_markup" (primary)  : cost x 1.23
    basis="gross_premium" (scenario): cost / 0.77
    """
    c_ = np.asarray(cost, dtype=float)
    if basis == "cost_markup":
        out = c_ * PREMIUM_MULTIPLIER
    elif basis == "gross_premium":
        out = c_ / PREMIUM_DIVISOR
    else:
        raise ValueError(f"unknown premium basis: {basis!r}")
    return np.round(out, ROUNDING_DP)


def explain_premium(row, tier_field="predicted_tier"):
    """
    Plain-English, individualised explanation of ONE person's premium.

    CRITICAL CONTRACT: the explanation must describe the tier that actually
    produced the premium. The premium is priced by the tier the CLASSIFIER
    predicted, so the explanation reads `predicted_tier` by default.

    A previous version read the observed `risk_tier` label instead. Because the
    classifier and the label disagree for 91 of 1,200 customers, those 91
    explanations contradicted their own premium - HW1182 was priced at $69,752
    from the High-tier model while the text called the premium "moderate",
    because its observed label was Medium. Passing `tier_field` makes the choice
    explicit and impossible to get wrong by accident.

    Returns (sentence, "; ".join(top risk factors)).
    """
    tier = str(row[tier_field])
    drivers, protectors = [], []

    if str(row["smoker"]).lower() == "yes":
        drivers.append(("Smoker", "is a smoker"))
    else:
        protectors.append("is a non-smoker")

    bmi = float(row["bmi"])
    if bmi >= 30:
        drivers.append(("High BMI", f"has a BMI of {bmi:.1f} (obese range)"))
    elif bmi >= 25:
        drivers.append(("Raised BMI", f"has a BMI of {bmi:.1f} (overweight range)"))
    elif bmi < 18.5:
        drivers.append(("Low BMI", f"has a BMI of {bmi:.1f} (underweight range)"))
    else:
        protectors.append(f"has a healthy BMI of {bmi:.1f}")

    age = float(row["age"])
    if age >= 50:
        drivers.append(("Age", f"is {age:.0f} years old"))
    elif age <= 30:
        protectors.append(f"is young ({age:.0f})")

    ex = float(row["exercise_freq"])
    if ex <= 2:
        drivers.append(("Low activity", f"exercises only {ex:.0f}x per week"))
    elif ex >= 5:
        protectors.append(f"exercises {ex:.0f}x per week")

    ch = int(row["children"])
    if ch >= 3:
        drivers.append(("Dependents", f"has {ch} dependents"))

    hs = float(row["health_score"])
    hs_txt = ("a strong Health Score" if hs >= 70 else
              "a mid-range Health Score" if hs >= 45 else
              "a low Health Score")
    level = {"High": "high", "Medium": "moderate", "Low": "low"}[tier]

    if drivers and tier != "Low":
        lead = ", ".join(d[1] for d in drivers[:3])
        sent = (f"The model places this customer in the {tier} risk tier, so the "
                f"premium is {level}. It is driven mainly by the fact that this "
                f"customer {lead}, alongside {hs_txt} ({hs:.0f}/100).")
    elif drivers:
        lead = ", ".join(d[1] for d in drivers[:3])
        sent = (f"The model places this customer in the Low risk tier, so the "
                f"premium is low overall. The main factor pushing it up is that "
                f"this customer {lead}, but with {hs_txt} ({hs:.0f}/100) they "
                f"remain in the Low tier.")
    else:
        sent = (f"The model places this customer in the {tier} risk tier, so the "
                f"premium is {level}. This customer "
                f"{', '.join(protectors[:3])}, and has {hs_txt} "
                f"({hs:.0f}/100).")

    top = [d[0] for d in drivers[:3]] or ["No elevated risk factors"]
    return sent, "; ".join(top)


# ========================================== 6. APPLICANT INPUT VALIDATION =====
# Valid categories and the numeric domain the models were trained on. Values
# outside the TRAINING domain are allowed but flagged (the model extrapolates);
# values outside the PLAUSIBLE domain, unknown categories and missing fields
# are rejected, so nothing is silently encoded as "all zeros".
VALID_CATEGORIES = {"sex": {"female", "male"}, "smoker": {"no", "yes"},
                    "region": {"east", "north", "south", "west"}}
PLAUSIBLE_RANGE = {"age": (18, 100), "bmi": (10, 70), "children": (0, 10),
                   "exercise_freq": (0, 7)}
TRAINING_RANGE = {"age": (18, 64), "bmi": (15.0, 55.0), "children": (0, 5),
                  "exercise_freq": (0, 7)}


def validate_applicants(df, feature_set_key="A_analytical"):
    """Return a cleaned copy of applicant rows, or raise ValueError.

    Adds `outside_training_range` (bool) so callers can flag extrapolation.
    """
    fs = FEATURE_SETS[feature_set_key]
    missing = [c for c in fs["all"] if c not in df.columns]
    if missing:
        raise ValueError(f"missing required field(s): {missing}")
    out = df.copy()
    for c in fs["num"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        if out[c].isna().any():
            raise ValueError(f"{c}: non-numeric or missing value")
        lo, hi = PLAUSIBLE_RANGE[c]
        if ((out[c] < lo) | (out[c] > hi)).any():
            raise ValueError(f"{c}: value outside plausible range {lo}-{hi}")
    for c in fs["cat"]:
        out[c] = out[c].astype(str).str.strip().str.lower()
        bad = set(out[c]) - VALID_CATEGORIES[c]
        if bad:
            raise ValueError(f"{c}: unknown category {sorted(bad)}; "
                             f"expected one of {sorted(VALID_CATEGORIES[c])}")
    flag = np.zeros(len(out), dtype=bool)
    for c in fs["num"]:
        lo, hi = TRAINING_RANGE[c]
        flag |= ((out[c] < lo) | (out[c] > hi)).to_numpy()
    out["outside_training_range"] = flag
    return out


# ================================================ 7. THE TWO-STAGE ENGINE =====
# One implementation used by run_pipeline.py (single split, repeated nested CV,
# deployment), the notebook addendum and the dashboard. Every preprocessing
# step lives inside an sklearn Pipeline that is CLONED per model, so an encoder
# is never shared between the classifier and the tier regressors.
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

INTERVAL_COVERAGE = 0.80          # nominal coverage of the dashboard interval
PRICING_MODES = ("hard", "weighted_raw", "weighted_calibrated")

# Monotone directions imposed on the ordinal Stage-1 classifier: a higher age,
# a higher BMI or being a smoker may never move an applicant to a LOWER tier.
# Other inputs are unconstrained (0).
MONOTONE_DIRECTIONS = {"age": 1, "bmi": 1, "smoker_yes": 1}


def encoded_names(feature_set_key):
    """Column names produced by make_preprocessor, in order (deterministic,
    because categories are fixed)."""
    fs = FEATURE_SETS[feature_set_key]
    names = list(fs["num"])
    for c in fs["cat"]:
        names += [f"{c}_{v}" for v in sorted(VALID_CATEGORIES[c])[1:]]
    return names


from sklearn.base import BaseEstimator, ClassifierMixin


class MonotoneOrdinalTree(ClassifierMixin, BaseEstimator):
    """Ordinal Stage-1 classifier with monotone constraints.

    Low < Medium < High is an ORDERED scale, so the 3-class problem is split
    into two binary questions (Frank & Hall, 2001): "is the tier at least
    Medium?" and "is the tier High?". Each is a depth-limited decision tree
    trained with sklearn's monotonic_cst, so P(tier >= Medium | x) and
    P(tier = High | x) can only rise with age, BMI and smoking. The predicted
    tier is High if P(High) >= 0.5, else Medium if P(>= Medium) >= 0.5, else
    Low - which makes the predicted tier itself monotone in those inputs.
    """

    def __init__(self, max_depth=4, feature_names=None, random_state=RANDOM_STATE):
        self.max_depth = max_depth
        self.feature_names = feature_names
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y, dtype=str)
        cst = [MONOTONE_DIRECTIONS.get(n, 0) for n in self.feature_names]
        mk = lambda: DecisionTreeClassifier(max_depth=self.max_depth,
                                            monotonic_cst=cst,
                                            random_state=self.random_state)
        self.tree_ge_medium_ = mk().fit(X, (y != "Low").astype(int))
        self.tree_high_ = mk().fit(X, (y == "High").astype(int))
        self.classes_ = np.array(TIERS, dtype=object)
        return self

    def _p1(self, tree, X):
        P = tree.predict_proba(X)
        return P[:, list(tree.classes_).index(1)] if 1 in tree.classes_ else np.zeros(len(X))

    def predict_proba(self, X):
        pm = self._p1(self.tree_ge_medium_, X)
        ph = np.minimum(self._p1(self.tree_high_, X), 1.0)
        pm = np.maximum(pm, ph)             # P(>=Medium) can never be below P(High)
        P = np.column_stack([1 - pm, pm - ph, ph])
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        pm = self._p1(self.tree_ge_medium_, X)
        ph = self._p1(self.tree_high_, X)
        return np.where(ph >= 0.5, "High", np.where(pm >= 0.5, "Medium", "Low")).astype(object)


def make_preprocessor(feature_set_key):
    """Categories are FIXED to the valid domain rather than learned from the
    rows being fitted. A tier subset (or an inner CV fold of one) can lack a
    category - e.g. no smokers among some Low-tier training rows - and a
    learned encoder would then reject, or silently mis-encode, a smoker at
    prediction time. With fixed categories every model sees the same columns;
    a column that is constant in a subset simply gets a zero coefficient."""
    fs = FEATURE_SETS[feature_set_key]
    cats = [sorted(VALID_CATEGORIES[c]) for c in fs["cat"]]
    return ColumnTransformer(
        [("num", "passthrough", fs["num"]),
         ("cat", OneHotEncoder(categories=cats, drop="first",
                               handle_unknown="error", sparse_output=False),
          fs["cat"])],
        verbose_feature_names_out=False)


def make_flat_model(feature_set_key):
    """The one-size-fits-all baseline: one linear regression for everyone."""
    return Pipeline([("pre", make_preprocessor(feature_set_key)),
                     ("model", LinearRegression())])


def _conformal_bounds(resid, coverage=INTERVAL_COVERAGE):
    """Finite-sample split-conformal quantiles of SIGNED residuals (y - yhat).

    Lower uses the floor((n+1)*a) order statistic, upper the ceil((n+1)*(1-a))
    one, a = (1 - coverage) / 2, so each tail is covered conservatively.
    """
    r = np.sort(np.asarray(resid, dtype=float))
    n = len(r)
    a = (1 - coverage) / 2
    # round first: (1 - 0.8) / 2 is 0.0999... in floating point, which would
    # otherwise floor 20 * a to 1 instead of 2
    k_lo = int(np.floor(round((n + 1) * a, 9)))
    k_hi = int(np.ceil(round((n + 1) * (1 - a), 9)))
    lo = r[k_lo - 1] if k_lo >= 1 else -np.inf
    hi = r[k_hi - 1] if k_hi <= n else np.inf
    return float(lo), float(hi), n


class TwoStageEngine:
    """Stage 1 classifies the risk tier; Stage 2 prices with that tier's model.

    Pricing modes
      hard                 cost = f_{argmax tier}(x)              (assignment design)
      weighted_raw         cost = sum_k P_tree(k|x) f_k(x)
      weighted_calibrated  cost = sum_k P_cal(k|x)  f_k(x)        (Platt-calibrated)
    Oracle routing (observed tier) is available only through predict_oracle()
    and is a benchmark, never a deployable mode.
    """

    def __init__(self, feature_set_key="A_analytical", depth=None,
                 depth_grid=DEPTH_GRID, calibrate=True, intervals=True,
                 stage1="tree", leaf_grid=LEAF_GRID, min_leaf=None,
                 monotone_gate=True, random_state=RANDOM_STATE):
        self.feature_set_key = feature_set_key
        self.stage1 = stage1
        self.leaf_grid = leaf_grid
        self.min_leaf = min_leaf
        self.monotone_gate = monotone_gate
        self.depth = depth
        self.depth_grid = depth_grid
        self.calibrate = calibrate
        self.intervals = intervals
        self.random_state = random_state

    # ---------------------------------------------------------------- fit --
    def fit(self, X, tier, cost):
        fs = FEATURE_SETS[self.feature_set_key]
        self.features_ = list(fs["all"])
        X = X[self.features_].reset_index(drop=True)
        tier = pd.Series(np.asarray(tier, dtype=str))
        cost = pd.Series(np.asarray(cost, dtype=float))
        if self.stage1 == "tree":
            clf_model = DecisionTreeClassifier(max_depth=self.depth or CLF_DEPTH,
                                               random_state=self.random_state)
        elif self.stage1 == "monotone_ordinal":
            clf_model = MonotoneOrdinalTree(max_depth=self.depth or CLF_DEPTH,
                                            feature_names=encoded_names(self.feature_set_key),
                                            random_state=self.random_state)
        else:
            raise ValueError(f"unknown stage1 {self.stage1!r}")
        base = Pipeline([("pre", make_preprocessor(self.feature_set_key)),
                         ("model", clf_model)])
        # Stage-2 tier models first: they do not depend on the classifier.
        self.regs_, self.reg_baseline_, self.reg_means_ = {}, {}, {}
        for t in TIERS:
            m = (tier == t).to_numpy()
            reg = Pipeline([("pre", make_preprocessor(self.feature_set_key)),
                            ("model", LinearRegression())]).fit(X[m], cost[m])
            self.regs_[t] = reg
            Z = reg.named_steps["pre"].transform(X[m])
            self.reg_means_[t] = Z.mean(axis=0)
            self.reg_baseline_[t] = float(reg.predict(X[m]).mean())
        # Stage 1: depth and minimum leaf size chosen by inner 4-fold CV on the
        # training rows; then candidates are taken in CV-rank order and the
        # first whose premiums never fall as age or BMI rises (on the fixed
        # monotonicity grid) is kept. Test rows play no part.
        self.selection_ = []
        if self.depth is None and self.depth_grid:
            inner = StratifiedKFold(4, shuffle=True, random_state=self.random_state)
            grid = {"model__max_depth": list(self.depth_grid)}
            if self.stage1 == "tree":
                grid["model__min_samples_leaf"] = list(self.leaf_grid)
            gs = GridSearchCV(base, grid, cv=inner, scoring="accuracy").fit(X, tier)
            res = pd.DataFrame(gs.cv_results_)
            # ties: prefer the shallower tree, then the larger leaves (simpler)
            keys, asc = ["rank_test_score", "param_model__max_depth"], [True, True]
            if "param_model__min_samples_leaf" in res:
                keys.append("param_model__min_samples_leaf"); asc.append(False)
            res = res.sort_values(keys, ascending=asc)
            cands = [(r["params"], float(r["mean_test_score"])) for _, r in res.iterrows()]
        else:
            fixed = {"model__max_depth": int(self.depth or CLF_DEPTH)}
            if self.stage1 == "tree":
                fixed["model__min_samples_leaf"] = int(self.min_leaf or 1)
            cands = [(fixed, None)]
        G = monotonicity_grid(self.feature_set_key) if self.monotone_gate else None
        chosen = None
        for params, score in cands:
            self.clf_ = clone(base).set_params(**params).fit(X, tier)
            if G is None:
                chosen = (params, score, None)
                break
            summ, _ = monotonicity_check(self, G)
            n_v = sum(s["n_adjacent_violations"] for s in summ.values())
            self.selection_.append({"params": {k.split("__")[1]: v for k, v in params.items()},
                                    "inner_cv_acc": score, "violations": n_v})
            if n_v == 0:
                chosen = (params, score, n_v)
                break
        if chosen is None:          # nothing passed: keep the best CV candidate
            params, score = cands[0]
            self.clf_ = clone(base).set_params(**params).fit(X, tier)
            chosen = (params, score, self.selection_[0]["violations"])
        self.depth_ = int(chosen[0]["model__max_depth"])
        self.min_leaf_ = int(chosen[0].get("model__min_samples_leaf", 1))
        self.depth_cv_ = chosen[1]
        self.gate_changed_choice_ = bool(self.selection_ and chosen[0] != cands[0][0])
        self.classes_ = list(self.clf_.classes_)
        if self.calibrate:
            # ensemble=False: calibrate the probabilities of THIS tree (fitted
            # on all training rows) using cross-validated predictions, so the
            # calibrated model and the hard-routing tree are the same tree.
            self.cal_ = CalibratedClassifierCV(
                clone(self.clf_), method="sigmoid", ensemble=False,
                cv=StratifiedKFold(4, shuffle=True, random_state=self.random_state)
            ).fit(X, tier)
        self.n_train_ = int(len(X))
        if self.intervals:
            self._fit_intervals(X, tier, cost)
        return self

    def _fit_intervals(self, X, tier, cost):
        """Cross-fitted residuals inside the TRAINING data only (5 folds, same
        depth and calibration), then tier-conditional (Mondrian) conformal
        quantiles per pricing mode. Test rows never touch this step."""
        skf = StratifiedKFold(5, shuffle=True, random_state=self.random_state)
        pred = {m: np.zeros(len(X)) for m in PRICING_MODES}
        ptier = np.empty(len(X), dtype=object)
        for tr, te in skf.split(X, tier):
            sub = TwoStageEngine(self.feature_set_key, depth=self.depth_,
                                 depth_grid=None, calibrate=self.calibrate,
                                 intervals=False, stage1=self.stage1,
                                 min_leaf=self.min_leaf_, monotone_gate=False,
                                 random_state=self.random_state).fit(
                X.iloc[tr], tier.iloc[tr], cost.iloc[tr])
            Xte = X.iloc[te]
            ptier[te] = sub.predict_tier(Xte)
            for m in PRICING_MODES:
                if m == "weighted_calibrated" and not self.calibrate:
                    continue
                pred[m][te] = sub.predict_cost(Xte, mode=m)
        self.interval_q_ = {}
        for m in PRICING_MODES:
            if m == "weighted_calibrated" and not self.calibrate:
                continue
            res = cost.to_numpy() - pred[m]
            self.interval_q_[m] = {}
            for t in TIERS:
                sel = ptier == t
                self.interval_q_[m][t] = _conformal_bounds(
                    res[sel] if sel.sum() >= 10 else res)

    # ------------------------------------------------------------ predict --
    def _X(self, X):
        return X[self.features_]

    def predict_proba(self, X, calibrated=False):
        src = self.cal_ if (calibrated and self.calibrate) else self.clf_
        P = src.predict_proba(self._X(X))
        cols = list(src.classes_)
        return pd.DataFrame(P, columns=cols)[TIERS].to_numpy()

    def predict_tier(self, X):
        return np.asarray(self.clf_.predict(self._X(X)), dtype=object)

    def tier_costs(self, X):
        Xf = self._X(X)
        return np.column_stack([self.regs_[t].predict(Xf) for t in TIERS])

    def mode_weights(self, X, mode="hard"):
        """Per-row weight given to each tier model (rows sum to 1)."""
        if mode == "hard":
            idx = pd.Series(self.predict_tier(X)).map(
                {t: i for i, t in enumerate(TIERS)}).to_numpy()
            W = np.zeros((len(idx), len(TIERS)))
            W[np.arange(len(idx)), idx] = 1.0
            return W
        if mode == "weighted_raw":
            return self.predict_proba(X, calibrated=False)
        if mode == "weighted_calibrated":
            return self.predict_proba(X, calibrated=True)
        raise ValueError(f"unknown pricing mode {mode!r}")

    def predict_cost(self, X, mode="hard"):
        return (self.mode_weights(X, mode) * self.tier_costs(X)).sum(axis=1)

    def predict_oracle(self, X, observed_tier):
        """BENCHMARK ONLY: routes on the observed label, unknown at quote time."""
        C = self.tier_costs(X)
        idx = pd.Series(np.asarray(observed_tier, dtype=str)).map(
            {t: i for i, t in enumerate(TIERS)}).to_numpy()
        return C[np.arange(len(idx)), idx]

    def predict_interval(self, X, mode="hard"):
        """Estimated 80% prediction interval for the annual claim cost."""
        yhat = self.predict_cost(X, mode)
        tiers = self.predict_tier(X)
        q = self.interval_q_[mode]
        lo = np.array([yhat[i] + q[t][0] for i, t in enumerate(tiers)])
        hi = np.array([yhat[i] + q[t][1] for i, t in enumerate(tiers)])
        return np.maximum(lo, 0.0), np.maximum(hi, np.maximum(lo, 0.0))

    def confidence(self, X):
        return self.predict_proba(X, calibrated=False).max(axis=1)

    # -------------------------------------------------------- explanation --
    def decision_rule(self, X):
        """Human-readable Stage-1 decision path for each row (the actual tree).

        For the ordinal classifier the path shown is the one that decided the
        boundary: the High-vs-rest tree for High (and for Medium, which means
        'not High'), the at-least-Medium tree for Low."""
        model = self.clf_.named_steps["model"]
        if isinstance(model, MonotoneOrdinalTree):
            tiers = self.predict_tier(X)
            r_h = self._paths(X, model.tree_high_)
            r_m = self._paths(X, model.tree_ge_medium_)
            return [r_m[i] if tiers[i] == "Low" else r_h[i] for i in range(len(tiers))]
        return self._paths(X, model)

    def _paths(self, X, estimator):
        pre = self.clf_.named_steps["pre"]
        tree = estimator.tree_
        names = list(pre.get_feature_names_out())
        Z = pre.transform(self._X(X))
        paths = estimator.decision_path(Z)
        rules = []
        for i in range(Z.shape[0]):
            nodes = paths.indices[paths.indptr[i]:paths.indptr[i + 1]]
            bounds, cats = {}, {}
            for nd in nodes:
                f = tree.feature[nd]
                if f < 0:
                    continue
                th = tree.threshold[nd]
                left = Z[i, f] <= th
                nm = names[f]
                if nm in NUM_FEATURES:
                    lo, hi = bounds.get(nm, (-np.inf, np.inf))
                    bounds[nm] = (lo, min(hi, th)) if left else (max(lo, th), hi)
                else:
                    base_, lvl = nm.split("_", 1)
                    if left:
                        cats.setdefault(base_, []).append(f"not {lvl}")
                    else:
                        cats[base_] = [lvl]
            parts = []
            for nm, (lo, hi) in bounds.items():
                lab = FEATURE_LABELS[nm]
                if np.isfinite(lo) and np.isfinite(hi):
                    parts.append(f"{lab} {lo:.1f}–{hi:.1f}")
                elif np.isfinite(lo):
                    parts.append(f"{lab} > {lo:.1f}")
                else:
                    parts.append(f"{lab} ≤ {hi:.1f}")
            for b, vals in cats.items():
                if len(vals) == 1 and not vals[0].startswith("not "):
                    parts.append(f"{FEATURE_LABELS[b]} = {vals[0]}")
                elif b == "smoker":
                    parts.append(f"{FEATURE_LABELS[b]} = no")
                elif b == "sex":
                    parts.append(f"{FEATURE_LABELS[b]} = female")
                else:
                    parts.append(f"{FEATURE_LABELS[b]} " + ", ".join(vals))
            rules.append("; ".join(parts) if parts else "root")
        return rules

    def contributions(self, X, mode="hard"):
        """Exact additive attribution of the Stage-2 estimate.

        For a linear tier model f_k(x) = b_k + w_k.z(x), the contribution of
        feature j relative to the average customer of tier k is
        w_kj * (z_j(x) - mean_k z_j) (linear SHAP under feature independence).
        With mode weights p_k the estimate is sum_k p_k f_k(x), so
        cost = sum_k p_k baseline_k + sum_j sum_k p_k contrib_kj, exactly.
        One-hot columns are summed back to their original field. Returns
        (baseline array, DataFrame of contributions by original field).
        """
        Xf = self._X(X)
        W = self.mode_weights(X, mode)
        out = None
        base = np.zeros(len(Xf))
        for k, t in enumerate(TIERS):
            reg = self.regs_[t]
            Z = reg.named_steps["pre"].transform(Xf)
            names = list(reg.named_steps["pre"].get_feature_names_out())
            C = (Z - self.reg_means_[t]) * reg.named_steps["model"].coef_
            df_c = pd.DataFrame(C, columns=names)
            grouped = pd.DataFrame(index=df_c.index)
            for f in self.features_:
                cols = [c for c in names if c == f or c.startswith(f + "_")]
                grouped[f] = df_c[cols].sum(axis=1)
            grouped = grouped.mul(W[:, k], axis=0)
            out = grouped if out is None else out + grouped
            base += W[:, k] * self.reg_baseline_[t]
        return base, out


FEATURE_LABELS = {"age": "age", "bmi": "BMI", "children": "dependents",
                  "exercise_freq": "exercise", "sex": "sex", "smoker": "smoker",
                  "region": "region"}


def _value_text(f, v):
    if f == "age":
        return f"age ({v:.0f})"
    if f == "bmi":
        return f"BMI ({v:.1f})"
    if f == "children":
        return f"{int(v)} dependent{'s' if int(v) != 1 else ''}"
    if f == "exercise_freq":
        return f"exercise ({v:.0f}x/week)"
    if f == "smoker":
        return "smoker" if str(v) == "yes" else "non-smoker"
    return f"{FEATURE_LABELS[f]} ({v})"


def explain_quote(engine, X, health_scores, health_bands, mode="hard", top_n=3):
    """Model-aware explanation for each row of X.

    Every statement maps to the engine's actual computation: the Stage-1
    decision path that chose the tier, and the exact additive attribution of
    the Stage-2 estimate. The Health Score is reported separately, as a
    descriptive indicator that NEITHER model uses.

    Returns a DataFrame: predicted_tier, tier_confidence, stage1_rule,
    model_drivers, premium_explanation.
    """
    X = X.reset_index(drop=True)
    tiers = engine.predict_tier(X)
    conf = engine.confidence(X)
    rules = engine.decision_rule(X)
    base, C = engine.contributions(X, mode)
    cost = engine.predict_cost(X, mode)
    W = engine.mode_weights(X, mode)
    rows = []
    for i in range(len(X)):
        t = tiers[i]
        ci = C.iloc[i]
        order = ci.abs().sort_values(ascending=False).index[:top_n]
        drv = [(f, float(ci[f])) for f in order if abs(ci[f]) >= 1]
        drv_txt = [f"{_value_text(f, X.loc[i, f])} {'+' if v >= 0 else '−'}${abs(v):,.0f}"
                   for f, v in drv]
        hb = str(health_bands[i])
        hs_view = ("an unfavourable" if hb in ("Poor", "Fair") else "a favourable")
        if mode == "hard":
            route = (f"The classifier predicts the {t} risk tier ({conf[i]:.0%} "
                     f"leaf confidence) from this customer's inputs "
                     f"[{rules[i]}]. The {t}-tier cost model then estimates "
                     f"${cost[i]:,.0f}")
            ref = f"the average {t}-tier customer (${base[i]:,.0f})"
        else:
            mix = ", ".join(f"{TIERS[k]} {W[i, k]:.0%}" for k in range(3)
                            if W[i, k] >= 0.05)
            route = (f"The classifier's most likely tier is {t} ({mix}). The "
                     f"estimate blends the three tier cost models by those "
                     f"probabilities: ${cost[i]:,.0f}")
            ref = f"the probability-weighted tier average (${base[i]:,.0f})"
        if drv_txt:
            route += (f"; relative to {ref}, the model attributes "
                      + ", ".join(drv_txt) + ".")
        else:
            route += "."
        route += (f" Separately, this customer's Health Score of "
                  f"{health_scores[i]:.0f}/100 ({hb}) indicates {hs_view} "
                  f"composite health profile; the score is descriptive and is "
                  f"not an input to either model.")
        rows.append({"predicted_tier": t, "tier_confidence": round(float(conf[i]), 4),
                     "stage1_rule": rules[i],
                     "model_drivers": "; ".join(drv_txt) or "none above $1",
                     "premium_explanation": route})
    return pd.DataFrame(rows)


def profile_indicators(row):
    """RULE-BASED profile indicators (fixed thresholds, NOT model output).

    Kept because underwriters read them, but labelled everywhere as profile
    indicators so they are never mistaken for model feature contributions.
    """
    ind = []
    if str(row["smoker"]).lower() == "yes":
        ind.append("Smoker")
    b = float(row["bmi"])
    if b >= 30:
        ind.append("BMI in obese range")
    elif b >= 25:
        ind.append("BMI in overweight range")
    elif b < 18.5:
        ind.append("BMI in underweight range")
    if float(row["age"]) >= 50:
        ind.append("Age 50+")
    if float(row["exercise_freq"]) <= 2:
        ind.append("Low activity (≤2x/week)")
    if int(row["children"]) >= 3:
        ind.append("3+ dependents")
    return "; ".join(ind) if ind else "No elevated indicators"


# ======================================== 8. MONOTONICITY / CONSISTENCY ======
MONO_AGE_GRID = np.arange(18, 65, 1.0)          # training age range, 1-year steps
MONO_BMI_GRID = np.arange(16, 48.01, 0.5)       # 16-48 (data 16.0-44.4), 0.5 steps
MONO_BASE = {"smoker": ["no", "yes"], "exercise_freq": [0, 3, 7],
             "children": [0, 2, 4], "sex": ["female", "male"],
             "region": ["east", "north", "south", "west"]}
MONO_BMI_LEVELS = [22.0, 28.0, 34.0]            # held fixed while age varies
MONO_AGE_LEVELS = [25, 40, 55]                  # held fixed while BMI varies


def monotonicity_grid(feature_set_key):
    """Every base profile x every step of the varied feature, one frame."""
    import itertools
    fs = FEATURE_SETS[feature_set_key]["all"]
    frames = []
    for feat, grid, fixed in (("age", MONO_AGE_GRID, {"bmi": MONO_BMI_LEVELS}),
                              ("bmi", MONO_BMI_GRID, {"age": MONO_AGE_LEVELS})):
        base = {k: v for k, v in {**MONO_BASE, **fixed}.items() if k in fs}
        keys = list(base)
        for pid, vals in enumerate(itertools.product(*[base[k] for k in keys])):
            P = pd.DataFrame([dict(zip(keys, vals))] * len(grid))
            P[feat] = grid
            P["varied"] = feat
            P["profile"] = f"{feat}-{pid}"
            P["step"] = np.arange(len(grid))
            frames.append(P)
    return pd.concat(frames, ignore_index=True)[fs + ["varied", "profile", "step"]]


def monotonicity_check(engine, grid=None, mode="hard", tol=0.01):
    """Premium(x + step) >= Premium(x) along age and BMI for every profile.

    Returns (summary by varied feature, DataFrame of every violation). A drop
    is attributed to 'tier switch' if the predicted tier changes between the
    two adjacent points, otherwise to the 'within-tier model'.
    """
    G = monotonicity_grid(engine.feature_set_key) if grid is None else grid
    prem = premium_from_cost(engine.predict_cost(G, mode))
    tier = engine.predict_tier(G)
    G = G.assign(premium=prem, tier=tier)
    nxt = G.groupby("profile").shift(-1)
    drop = G.premium - nxt.premium
    bad = (nxt.step.notna()) & (drop > tol)
    V = G[bad].assign(premium_next=nxt.premium[bad], tier_next=nxt.tier[bad],
                      drop=drop[bad])
    V["stage"] = np.where(V.tier != V.tier_next, "tier switch", "within-tier model")
    summ = {}
    for feat in ("age", "bmi"):
        g = G[G.varied == feat]
        v = V[V.varied == feat]
        n_prof = g.profile.nunique()
        summ[feat] = {"n_profiles": int(n_prof), "n_points": int(len(g)),
                      "n_profiles_with_violation": int(v.profile.nunique()),
                      "pct_profiles_with_violation": float(v.profile.nunique() / n_prof * 100),
                      "n_adjacent_violations": int(len(v)),
                      "max_premium_drop": float(v["drop"].max()) if len(v) else 0.0,
                      "by_stage": v.stage.value_counts().to_dict()}
    return summ, V


# ============================================ 9. FIELD LINEAGE DICTIONARY ====
FIELD_DESCRIPTIONS = {
    "customer_id": "Pseudonymous customer reference (not a predictor)",
    "age": "Age in years as supplied (year-difference convention; see age_dob_diff)",
    "sex": "male / female",
    "bmi": "Body Mass Index; missing values median-imputed in cleaning",
    "weight_kg": "Weight in kg; redundant with bmi (r = 0.987), not a predictor",
    "children": "Number of dependents",
    "smoker": "yes / no",
    "region": "north / south / east / west",
    "exercise_freq": "Workouts per week 0-7; missing values median-imputed",
    "date_of_birth": "Date of birth; redundant with age, used only for the age audit",
    "favorite_color": "Irrelevant to medical cost; dropped",
    "zodiac_sign": "Irrelevant to medical cost; dropped (ANOVA p = 0.82)",
    "lucky_number": "Irrelevant to medical cost; dropped",
    "preferred_contact": "Servicing channel, not a risk factor; dropped",
    "marketing_opt_in": "Marketing consent, not a risk factor; dropped",
    "annual_charge": "Observed annual medical claim cost (Stage-2 target)",
    "risk_tier": "Observed risk tier (Stage-1 target); never used at prediction time",
    "age_from_dob": "Exact age on REFERENCE_DATE from date_of_birth (audit column)",
    "age_dob_diff": "Stored age minus exact age (audit column; 0 or 1)",
    "health_score": "Descriptive Health Score = SUM(metric score x weight), 0-100, higher = healthier; NOT a model input",
    "smoker_score": "Health metric score 0-100 (100 = non-smoker)",
    "age_score": "Health metric score 0-100 (100 = age 18)",
    "bmi_score": "Health metric score 0-100 (100 = WHO healthy band)",
    "exercise_score": "Health metric score 0-100 (100 = 7 workouts/week)",
    "health_band": "Poor / Fair / Good / Excellent band over health_score",
    "age_group": "Age reporting band",
    "bmi_category": "WHO BMI category",
    "is_smoker": "Binary smoker flag for grouping",
    "oof_predicted_tier": "Out-of-fold predicted tier (recommended model; model never saw this customer)",
    "oof_tier_confidence": "Leaf purity of the out-of-fold tree for the predicted tier",
    "oof_predicted_cost": "Out-of-fold predicted annual claim cost (final pricing mode)",
    "oof_interval_low": "Lower bound, estimated 80% prediction interval for the claim cost (out-of-fold)",
    "oof_interval_high": "Upper bound, estimated 80% prediction interval for the claim cost (out-of-fold)",
    "oof_estimated_premium": "Out-of-fold estimated premium = oof_predicted_cost x 1.23",
    "oof_premium_grossup_scenario": "Sensitivity only: oof_predicted_cost / 0.77",
    "deployment_predicted_tier": "Tier from the saved deployment model (fitted on all rows; in-sample here)",
    "deployment_predicted_cost": "Cost from the saved deployment model (in-sample here)",
    "deployment_estimated_premium": "Premium from the saved deployment model (in-sample here)",
    "tier_agreement": "match / differs: observed tier vs out-of-fold predicted tier",
    "stage1_rule": "Decision path of the Stage-1 tree that chose the predicted tier",
    "model_drivers": "Top Stage-2 attributions (exact additive, USD vs tier average)",
    "profile_indicators": "RULE-BASED profile indicators (fixed thresholds; not model output)",
    "premium_explanation": "Plain-English explanation written from the predicted tier and the model attributions",
}


def build_field_lineage(raw_cols, clean_cols, eng_cols, enriched_cols):
    """One row per field ever present, with where it exists and its role."""
    order = list(dict.fromkeys(list(raw_cols) + list(eng_cols) + list(enriched_cols)))
    rows = []
    for c in order:
        in_raw, in_eng, in_enr = c in raw_cols, c in eng_cols, c in enriched_cols
        if c in FEATURES_RESTRICTED:
            role = "Modelling feature (Models A and B)"
        elif c in FEATURES:
            role = "Modelling feature (Model A only)"
        elif c in ("annual_charge", "risk_tier"):
            role = "Target"
        elif c in IRRELEVANT or c in REDUNDANT or c == "weight_kg":
            role = "Dropped from modelling"
        elif c == "customer_id":
            role = "Identifier"
        elif not in_raw and not in_eng:
            role = "Prediction output"
        elif not in_raw:
            role = "Derived (descriptive)"
        else:
            role = "Retained"
        status = ("Transformed (imputed)" if c in ("bmi", "exercise_freq") else
                  "Transformed (labels standardised)" if c in ("sex", "smoker", "region", "risk_tier",
                                                               "zodiac_sign", "favorite_color",
                                                               "preferred_contact", "marketing_opt_in") else
                  "Raw" if in_raw else "Derived")
        rows.append({"field": c, "role": role, "status": status,
                     "in_raw": in_raw, "in_cleaned": c in clean_cols,
                     "in_engineered": in_eng,
                     "in_model_A": c in FEATURES, "in_model_B": c in FEATURES_RESTRICTED,
                     "in_enriched": in_enr,
                     "description": FIELD_DESCRIPTIONS.get(c, "")})
    return pd.DataFrame(rows)


# ======================================= 10. REPEATED NESTED CROSS-VALIDATION =
from sklearn.model_selection import RepeatedStratifiedKFold

CV_REPEATS = 10
CV_FOLDS = 5


def repeated_cv_splits(tier, n_repeats=CV_REPEATS, n_splits=CV_FOLDS,
                       random_state=RANDOM_STATE):
    """The ONE set of outer splits shared by every model compared.

    Stratified on risk_tier: the tier mix drives the cost distribution, so an
    unstratified fold could hold almost no High-tier customers.
    """
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=random_state)
    return list(rskf.split(np.zeros(len(tier)), np.asarray(tier, dtype=str)))


ENGINE_VARIANTS = {
    # the configuration used before the monotonicity audit
    "original": {"leaf_grid": [1], "monotone_gate": False},
    # final: depth x minimum-leaf-size search + monotonicity acceptance gate
    "final": {},
}


def _evaluate_outer_fold(df, feature_set_key, variant, s, tr, te, n_splits,
                         explain=False):
    rep, fold = divmod(s, n_splits)
    tier_all = df["risk_tier"].astype(str).to_numpy()
    cost_all = df["annual_charge"].to_numpy(dtype=float)
    feats = FEATURE_SETS[feature_set_key]["all"]
    Xtr, Xte = df.iloc[tr], df.iloc[te]
    eng_ = TwoStageEngine(feature_set_key, **ENGINE_VARIANTS[variant]).fit(
        Xtr, tier_all[tr], cost_all[tr])
    mono, _ = monotonicity_check(eng_)
    flat = make_flat_model(feature_set_key).fit(Xtr[feats], cost_all[tr])
    rec = pd.DataFrame({
        "repetition": rep, "fold": fold, "row": te,
        "customer_id": df["customer_id"].iloc[te].to_numpy(),
        "model": feature_set_key, "variant": variant, "depth": eng_.depth_,
        "min_leaf": eng_.min_leaf_,
        "fold_mono_violations": sum(v["n_adjacent_violations"] for v in mono.values()),
        "actual_cost": cost_all[te], "actual_tier": tier_all[te],
        "predicted_tier": eng_.predict_tier(Xte),
        "confidence": eng_.confidence(Xte),
        "pred_flat": flat.predict(Xte[feats]),
        "pred_oracle_BENCHMARK": eng_.predict_oracle(Xte, tier_all[te]),
    })
    for m in PRICING_MODES:
        rec[f"pred_{m}"] = eng_.predict_cost(Xte, m)
    for cal, tag in ((False, "raw"), (True, "cal")):
        P = eng_.predict_proba(Xte, calibrated=cal)
        for k, t in enumerate(TIERS):
            rec[f"p_{tag}_{t}"] = P[:, k]
    for m in ("hard", "weighted_calibrated"):
        lo, hi = eng_.predict_interval(Xte, m)
        rec[f"lo_{m}"], rec[f"hi_{m}"] = lo, hi
    if explain:
        ex = explain_quote(eng_, Xte, Xte["health_score"].to_numpy(),
                           Xte["health_band"].astype(str).to_numpy(), mode="hard")
        for c in ("stage1_rule", "model_drivers", "premium_explanation"):
            rec[c] = ex[c].to_numpy()
    return rec


def repeated_cv_evaluate(df, feature_set_key, splits, n_splits=CV_FOLDS,
                         variant="final", explain_repetition=None, n_jobs=1):
    """Repeated nested CV of the complete two-stage engine.

    For every outer fold: depth and leaf size are tuned by inner 4-fold CV and
    gated for monotonicity, probabilities are Platt-calibrated by inner 4-fold
    CV, interval quantiles come from an inner 5-fold cross-fit - all inside the
    outer TRAINING rows. The outer test fold is predicted once. The flat
    baseline uses the same outer split. Returns one row per (repetition,
    customer). Outer folds run in parallel when n_jobs > 1; results do not
    depend on n_jobs (every step is seeded).
    """
    from joblib import Parallel, delayed
    df = df.reset_index(drop=True)
    recs = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_outer_fold)(
            df, feature_set_key, variant, s, tr, te, n_splits,
            explain=(explain_repetition is not None
                     and s // n_splits == explain_repetition))
        for s, (tr, te) in enumerate(splits))
    return pd.concat(recs, ignore_index=True)


def _metrics(y, p):
    err = y - p
    return {"MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}


METHOD_COLUMNS = {"Flat regression": "pred_flat",
                  "Two-stage, hard routing": "pred_hard",
                  "Two-stage, weighted (raw tree prob.)": "pred_weighted_raw",
                  "Two-stage, weighted (calibrated prob.)": "pred_weighted_calibrated",
                  "Oracle tier (BENCHMARK ONLY)": "pred_oracle_BENCHMARK"}


def summarise_repeated_cv(P, n_boot=5000, random_state=RANDOM_STATE):
    """Repetition-level distributions plus a customer-level bootstrap CI.

    The 50 fold results are NOT independent (every customer appears in all ten
    repetitions), so no CI is computed from them. Instead:
      * each repetition is one complete cross-fitted prediction of all
        customers -> 10 repetition-level metrics (mean/median/sd/min/max);
      * for the CI, each customer's absolute error is averaged over the ten
        repetitions, and customers are resampled with replacement
        (percentile bootstrap). This captures uncertainty from which customers
        were sampled; it does not fully capture training-set variability, so
        it is an approximate interval (Bates, Hastie & Tibshirani, 2023).
    """
    rng = np.random.default_rng(random_state)
    rep_rows = []
    for (rep,), g in P.groupby(["repetition"]):
        y = g.actual_cost.to_numpy()
        row = {"repetition": rep,
               "tier_accuracy": float((g.actual_tier == g.predicted_tier).mean())}
        for name, col in METHOD_COLUMNS.items():
            for k, v in _metrics(y, g[col].to_numpy()).items():
                row[f"{name}|{k}"] = v
        rep_rows.append(row)
    REP = pd.DataFrame(rep_rows)
    stats_ = {}
    for name in METHOD_COLUMNS:
        stats_[name] = {}
        for k in ("MAE", "RMSE", "R2"):
            v = REP[f"{name}|{k}"]
            stats_[name][k] = {"mean": float(v.mean()), "median": float(v.median()),
                               "sd": float(v.std(ddof=1)), "min": float(v.min()),
                               "max": float(v.max())}
    # per-customer absolute errors averaged across repetitions
    A = {name: P.assign(e=np.abs(P.actual_cost - P[col])).groupby("row").e.mean()
         for name, col in METHOD_COLUMNS.items()}
    flat = A["Flat regression"].to_numpy()
    n = len(flat)
    idx = rng.integers(0, n, size=(n_boot, n))
    fm = flat[idx].mean(axis=1)
    comp = {}
    for name in METHOD_COLUMNS:
        if name == "Flat regression":
            continue
        e = A[name].to_numpy()
        em = e[idx].mean(axis=1)
        impr = (1 - em / fm) * 100
        rep_impr = (1 - REP[f"{name}|MAE"] / REP["Flat regression|MAE"]) * 100
        comp[name] = {
            "MAE_mean": float(e.mean()), "flat_MAE_mean": float(flat.mean()),
            "improvement_pct_point": float((1 - e.mean() / flat.mean()) * 100),
            "improvement_pct_CI95": [float(np.percentile(impr, 2.5)),
                                     float(np.percentile(impr, 97.5))],
            "MAE_CI95": [float(np.percentile(em, 2.5)), float(np.percentile(em, 97.5))],
            "rep_improvement_pct": {"mean": float(rep_impr.mean()),
                                    "median": float(rep_impr.median()),
                                    "sd": float(rep_impr.std(ddof=1)),
                                    "min": float(rep_impr.min()),
                                    "max": float(rep_impr.max())},
        }
    # paired comparison of pricing modes, same customers, same splits
    pair = {}
    base = A["Two-stage, hard routing"].to_numpy()
    for name in ("Two-stage, weighted (raw tree prob.)",
                 "Two-stage, weighted (calibrated prob.)"):
        d = A[name].to_numpy() - base            # negative = weighted is better
        dm = d[idx].mean(axis=1)
        rep_d = REP[f"{name}|MAE"] - REP["Two-stage, hard routing|MAE"]
        pair[name] = {"MAE_diff_vs_hard": float(d.mean()),
                      "CI95": [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
                      "reps_better_than_hard": int((rep_d < 0).sum()),
                      "n_reps": int(len(rep_d)),
                      "customers_better": int((d < 0).sum()),
                      "customers_worse": int((d > 0).sum())}
    return REP, {"by_method": stats_, "vs_flat": comp, "weighted_vs_hard": pair,
                 "ci_method": ("Customer-level percentile bootstrap (n_boot="
                               f"{n_boot}) on repetition-averaged absolute errors; "
                               "repetition-level spread reported separately. The 50 "
                               "fold scores are not treated as independent.")}


def calibration_metrics(P, tag="cal", n_bins=10):
    """Multiclass Brier score, log loss and top-label ECE over all outer rows."""
    probs = P[[f"p_{tag}_{t}" for t in TIERS]].to_numpy()
    Y = np.column_stack([(P.actual_tier == t).to_numpy() for t in TIERS]).astype(float)
    brier = float(np.mean(np.sum((probs - Y) ** 2, axis=1)))
    p_true = np.clip((probs * Y).sum(axis=1), 1e-12, 1)
    logloss = float(-np.mean(np.log(p_true)))
    top = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == Y.argmax(axis=1)).astype(float)
    bins = np.minimum((top * n_bins).astype(int), n_bins - 1)
    ece, rel = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - top[m].mean())
            rel.append({"bin": b, "n": int(m.sum()), "mean_conf": float(top[m].mean()),
                        "accuracy": float(correct[m].mean())})
    return {"brier": brier, "log_loss": logloss, "ece_top_label": float(ece),
            "reliability": rel}
