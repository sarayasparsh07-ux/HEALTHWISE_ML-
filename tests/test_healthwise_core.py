"""
Automated tests for healthwise_core.py and the data pipeline.

Run from the submission root:   python -m pytest -q
Tests use the supplied raw file (data/healthwise.csv) and small, controlled
synthetic inputs. None depends on a particular customer ID or on any file the
pipeline writes, except the artefact tests, which skip if the pipeline has not
been run yet.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import healthwise_core as hc  # noqa: E402

RAW = os.path.join(ROOT, "data", "healthwise.csv")


# ----------------------------------------------------------------- fixtures --
@pytest.fixture(scope="session")
def engineered():
    raw = hc.load_raw(RAW)
    clean, _ = hc.clean(raw)
    weights, _ = hc.derive_health_weights(clean)
    return raw, clean, hc.engineer(clean, weights), weights


@pytest.fixture(scope="session")
def engine_A(engineered):
    eng = engineered[2]
    return hc.TwoStageEngine("A_analytical").fit(eng, eng.risk_tier, eng.annual_charge)


@pytest.fixture(scope="session")
def engine_B(engineered):
    eng = engineered[2]
    return hc.TwoStageEngine("B_restricted").fit(eng, eng.risk_tier, eng.annual_charge)


@pytest.fixture
def applicants():
    """Controlled applicant profiles spanning the risk range."""
    return pd.DataFrame({
        "age": [22, 35, 48, 58, 63, 30],
        "bmi": [21.5, 27.0, 31.2, 36.9, 24.0, 18.0],
        "children": [0, 1, 2, 3, 0, 4],
        "exercise_freq": [6, 3, 1, 0, 2, 7],
        "sex": ["female", "male", "female", "male", "female", "male"],
        "smoker": ["no", "no", "yes", "yes", "no", "yes"],
        "region": ["north", "south", "east", "west", "north", "east"],
    })


# ------------------------------------------------------------ 1-2 premiums --
def test_premium_formula_cost_markup():
    cost = np.array([1000.0, 2500.5, 47333.33])
    expected = np.round(cost * (1 + hc.EXPENSE_RATIO + hc.PROFIT_MARGIN), 2)
    assert np.array_equal(hc.premium_from_cost(cost), expected)
    assert hc.PREMIUM_MULTIPLIER == pytest.approx(1.23)


def test_premium_grossup_is_sensitivity_only():
    assert hc.premium_from_cost([770.0], "gross_premium")[0] == pytest.approx(1000.0)
    with pytest.raises(ValueError):
        hc.premium_from_cost([100.0], "marketing_round_up")


def test_premiums_finite_and_positive(engine_A, engineered):
    eng = engineered[2]
    prem = hc.premium_from_cost(engine_A.predict_cost(eng))
    assert np.isfinite(prem).all()
    assert (prem > 0).all()


# --------------------------------------------- 3 explanation uses predicted --
def test_explanations_reference_predicted_tier(engine_A, engineered):
    eng = engineered[2]
    ex = hc.explain_quote(engine_A, eng, eng.health_score.to_numpy(),
                          eng.health_band.astype(str).to_numpy())
    pred = engine_A.predict_tier(eng)
    assert (ex.predicted_tier.to_numpy() == pred).all()
    for t, s in zip(pred, ex.premium_explanation):
        assert f"predicts the {t} risk tier" in s
        others = [o for o in hc.TIERS if o != t]
        assert not any(f"predicts the {o} risk tier" in s for o in others)
    # rows whose OBSERVED tier differs must still be explained by the prediction
    differ = eng.risk_tier.astype(str).to_numpy() != pred
    assert differ.any()
    for t, s in zip(pred[differ], ex.premium_explanation[differ]):
        assert f"{t}-tier cost model then estimates" in s


def test_explanations_complete_and_honest_about_health_score(engine_B, engineered):
    eng = engineered[2]
    ex = hc.explain_quote(engine_B, eng, eng.health_score.to_numpy(),
                          eng.health_band.astype(str).to_numpy())
    assert ex.premium_explanation.str.len().gt(80).all()
    assert ex.premium_explanation.str.contains("not an input to either model").all()
    # Model B uses neither sex nor region, so its attributions never cite them
    assert not ex.model_drivers.str.contains(r"\bsex\b|\bregion\b").any()


# ---------------------------------------------------------- 4-6 Health Score --
def test_health_score_weighted_sum_manual():
    w = {"smoker": 0.4, "age": 0.3, "bmi": 0.2, "exercise_freq": 0.1}
    df = pd.DataFrame({"smoker": ["yes"], "age": [41], "bmi": [30.0],
                       "exercise_freq": [3.5]})
    # metric scores by hand: smoker 0; age 100*(64-41)/46 = 50; bmi 100-(30-24.9)*4.5
    # = 77.05; exercise 100*3.5/7 = 50
    manual = 0.4 * 0 + 0.3 * 50 + 0.2 * 77.05 + 0.1 * 50
    score, parts = hc.health_score(df, w)
    assert score.iloc[0] == pytest.approx(round(manual, 2))
    assert parts.iloc[0].tolist() == pytest.approx([0, 50, 77.05, 50])


def test_health_weights_sum_to_one(engineered):
    w = engineered[3]
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(v >= 0 for v in w.values())
    assert set(w) == {"smoker", "age", "bmi", "exercise_freq"}


def test_health_score_is_never_a_model_feature(engine_A, engine_B, engineered):
    for fs in hc.FEATURE_SETS.values():
        assert not any("health" in c for c in fs["all"])
    for e in (engine_A, engine_B):
        assert not any("health" in c for c in e.features_)
    assert not any("health" in c for c in hc.modeling_frame(engineered[2]).columns)


# ----------------------------------------------------- 7 dictionary/schema --
def test_field_lineage_matches_enriched_columns():
    raw_cols = ["customer_id", "age", "bmi"]
    eng_cols = raw_cols + ["health_score"]
    enriched = ["customer_id", "age", "health_score", "oof_predicted_tier"]
    lin = hc.build_field_lineage(raw_cols, raw_cols, eng_cols, enriched)
    assert set(lin[lin.in_enriched].field) == set(enriched)
    assert lin.field.is_unique


def test_exported_dictionary_matches_exported_dataset():
    dd = os.path.join(ROOT, "data", "data_dictionary.csv")
    en = os.path.join(ROOT, "data", "healthwise_enriched.csv")
    if not (os.path.exists(dd) and os.path.exists(en)):
        pytest.skip("pipeline outputs not built yet")
    d = pd.read_csv(dd)
    cols = list(pd.read_csv(en, nrows=1).columns)
    assert set(d[d.in_enriched].field) == set(cols)
    assert d.description.fillna("").str.len().gt(0).all()


# ------------------------------------------------------- 8-9 routing/pricing --
def test_hard_routing_uses_predicted_tier(engine_A, applicants):
    C = engine_A.tier_costs(applicants)
    t = engine_A.predict_tier(applicants)
    idx = [hc.TIERS.index(x) for x in t]
    assert np.allclose(engine_A.predict_cost(applicants, "hard"),
                       C[np.arange(len(idx)), idx])


def test_probability_weighted_prediction(engine_A, applicants):
    for mode, cal in (("weighted_raw", False), ("weighted_calibrated", True)):
        P = engine_A.predict_proba(applicants, calibrated=cal)
        assert np.allclose(P.sum(axis=1), 1.0)
        expected = (P * engine_A.tier_costs(applicants)).sum(axis=1)
        assert np.allclose(engine_A.predict_cost(applicants, mode), expected)


def test_attributions_are_exactly_additive(engine_A, applicants):
    for mode in ("hard", "weighted_calibrated"):
        base, C = engine_A.contributions(applicants, mode)
        assert np.allclose(base + C.sum(axis=1).to_numpy(),
                           engine_A.predict_cost(applicants, mode))


# --------------------------------------------------------- 10 intervals ------
def test_prediction_interval_bounds(engine_A, applicants):
    lo, hi = engine_A.predict_interval(applicants, "hard")
    assert (lo <= hi).all()
    assert (lo >= 0).all()
    assert np.isfinite(hi).all()


def test_conformal_quantiles_finite_sample():
    r = np.arange(1, 20, dtype=float)          # n = 19 -> (n+1)*0.1 = 2, *0.9 = 18
    lo, hi, n = hc._conformal_bounds(r, 0.80)
    assert (lo, hi, n) == (2.0, 18.0, 19)


# ------------------------------------------------- input validation -----------
def test_validation_rejects_missing_field(applicants):
    with pytest.raises(ValueError, match="missing required field"):
        hc.validate_applicants(applicants.drop(columns=["bmi"]))


def test_validation_rejects_unknown_category(applicants):
    bad = applicants.assign(region=["north", "south", "east", "west", "north", "mars"])
    with pytest.raises(ValueError, match="unknown category"):
        hc.validate_applicants(bad)


def test_validation_rejects_implausible_values_and_flags_extrapolation(applicants):
    with pytest.raises(ValueError, match="plausible range"):
        hc.validate_applicants(applicants.assign(bmi=[21, 27, 31, 36, 24, 95]))
    ok = hc.validate_applicants(applicants.assign(age=[22, 35, 48, 58, 63, 80]))
    assert ok.outside_training_range.tolist() == [False] * 5 + [True]


def test_restricted_model_ignores_sex_and_region(engine_B, applicants):
    flipped = applicants.assign(sex=applicants.sex[::-1].to_numpy(),
                                region="west")
    assert np.allclose(engine_B.predict_cost(applicants), engine_B.predict_cost(flipped))


# ------------------------------------------- monotonicity and reproducibility --
def test_premium_monotone_in_age_and_bmi(engine_A, engine_B):
    for e in (engine_A, engine_B):
        summ, V = hc.monotonicity_check(e)
        assert len(V) == 0, V.head()
        assert summ["age"]["n_profiles"] > 0 and summ["bmi"]["n_profiles"] > 0


def test_reproducible_with_fixed_seed(engineered, applicants):
    eng = engineered[2]
    a = hc.TwoStageEngine("B_restricted", intervals=False).fit(eng, eng.risk_tier, eng.annual_charge)
    b = hc.TwoStageEngine("B_restricted", intervals=False).fit(eng, eng.risk_tier, eng.annual_charge)
    assert np.array_equal(a.predict_cost(applicants), b.predict_cost(applicants))


def test_row_counts_preserved(engineered):
    raw, clean, eng, _ = engineered
    assert len(raw) == len(clean) + int(raw.duplicated().sum())
    assert len(eng) == len(clean)
    assert clean.isna().sum().sum() == 0


# ---------------------------------------------------------- saved artefacts --
@pytest.mark.parametrize("name", ["healthwise_model.joblib",
                                  "healthwise_model_restricted.joblib"])
def test_saved_models_load_and_predict(name, applicants):
    path = os.path.join(ROOT, "models", name)
    if not os.path.exists(path):
        pytest.skip("pipeline outputs not built yet")
    import joblib
    bundle = joblib.load(path)
    e = bundle["engine"]
    cost = e.predict_cost(applicants, bundle["pricing_mode"])
    assert np.isfinite(cost).all() and (cost > 0).all()
    lo, hi = e.predict_interval(applicants, bundle["pricing_mode"])
    assert (lo <= hi).all()
    meta = json.load(open(os.path.join(ROOT, "models", "model_metadata.json")))
    assert meta["models"][name]["features"] == e.features_
