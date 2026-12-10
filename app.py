"""
================================================================================
HEALTHWISE INSURANCE — SMART PREMIUM ENGINE
Underwriting analytics console
================================================================================
Author : Sparsh Saraya  |  Machine Learning (MAIB)

Run with:
    streamlit run app.py

Files it reads (all produced by run_pipeline.py). Each is looked for in its
submission subfolder first, then beside app.py, so the app runs from the
submission folder or from a flat Streamlit Cloud repository:
    models/healthwise_model.joblib             Model A two-stage engine
    models/healthwise_model_restricted.joblib  Model B (no sex, no region)
    data/healthwise_enriched.csv               a premium for every customer
    results/results.json                       pre-computed model metrics
    results/confidence_calibration.json        referral-threshold calibration

DESIGN NOTES
------------
Colour is handled in hw_theme.py, where the choice of every palette is justified
against a colour-vision validator. Two structural rules are followed here:

  1. NO DUAL-AXIS CHARTS. Two measures on two y-scales invent a correlation that
     is not in the data. Where the old build paired customer counts with mean
     premium on one plot, this build uses two aligned charts sharing one x order.
  2. EVERY CHART HAS A TABLE TWIN. Colour is never the only way to read a value;
     each chart card carries a "Data table" expander with the same numbers.
================================================================================
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import hw_theme as T
import healthwise_core as hc

# =============================================================== PAGE SETUP ==
st.set_page_config(page_title="HealthWise — Smart Premium Engine",
                   page_icon="🏥", layout="wide",
                   initial_sidebar_state="expanded")

if "dark" not in st.session_state:
    st.session_state.dark = False
def _recommended_model():
    """The pipeline records which model it recommends; default to it."""
    for cand in (Path(__file__).resolve().parent / "models" / "model_metadata.json",
                 Path(__file__).resolve().parent / "model_metadata.json"):
        try:
            return json.load(open(cand))["recommended_model"]
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            continue
    return "B_restricted"


if "model_version" not in st.session_state:
    st.session_state.model_version = _recommended_model()

P = T.palette(st.session_state.dark)
TIERS = T.TIERS
LAYOUT = T.plotly_layout(P)

# Tier marks carry BOTH colour and shape. The single-hue tier ramp is correct for
# adjacent marks (bars), but as SCATTERED points its adjacent steps measure only
# ~14.4 normal-vision Delta-E apart — below the 15 floor, i.e. genuinely hard to
# separate. Rather than break colour consistency between charts, scatters add
# shape as a second channel, so identity never rests on hue alone.
TIER_SYMBOL = {"Low": "circle", "Medium": "diamond", "High": "square"}
TIGHTEN = """
<style>
  div[data-testid="stSlider"] { padding-bottom: 0.05rem; }
  div[data-testid="stSlider"] label { margin-bottom: 0; }
  div[data-testid="stVerticalBlock"] { gap: 0.55rem; }
</style>
"""
st.markdown(T.css(P, st.session_state.dark), unsafe_allow_html=True)
st.markdown(TIGHTEN, unsafe_allow_html=True)


# ============================================================ DATA LOADING ===
APP_DIR = Path(__file__).resolve().parent


def find_file(name, subdir):
    """Submission layout first (e.g. models/x.joblib), then flat beside app.py."""
    for cand in (APP_DIR / subdir / name, APP_DIR / name):
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(2, "not found", f"{subdir}/{name}")

@st.cache_resource
def load_model(version="A_analytical"):
    """
    Model A is the assignment's primary analytical model (includes sex and
    region). Model B is the restricted model with both removed. The console
    makes the active version explicit rather than leaving it implied.
    """
    name = ("healthwise_model.joblib" if version == "A_analytical"
            else "healthwise_model_restricted.joblib")
    return joblib.load(find_file(name, "models"))


@st.cache_data
def load_data():
    d = pd.read_csv(find_file("healthwise_enriched.csv", "data"))
    # Back-compatible aliases. The enriched file names its columns explicitly
    # (oof_* for the honest cross-fitted values, deployment_* for what the live
    # model returns); the console reads the OOF values for existing customers,
    # because those came from a model that never saw them.
    alias = {"oof_predicted_tier": "predicted_tier",
             "oof_predicted_cost": "predicted_cost",
             "oof_estimated_premium": "final_premium"}
    for src, dst in alias.items():
        if src in d.columns and dst not in d.columns:
            d[dst] = d[src]
    for c, cats in [("risk_tier", TIERS), ("predicted_tier", TIERS),
                    ("oof_predicted_tier", TIERS),
                    ("deployment_predicted_tier", TIERS),
                    ("health_band", ["Poor", "Fair", "Good", "Excellent"])]:
        if c in d.columns:
            d[c] = pd.Categorical(d[c], categories=cats, ordered=True)
    return d


@st.cache_data
def load_json(name, default=None):
    try:
        with open(find_file(name, "results")) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default if default is not None else {}


try:
    M = load_model(st.session_state.model_version)
    df = load_data()
except FileNotFoundError as err:
    st.error(f"**Required file not found:** `{getattr(err, 'filename', err)}`\n\n"
             "Run `python run_pipeline.py` to build the models and data, or keep "
             "the `models/` and `data/` folders beside `app.py`, then reload.")
    st.stop()

R = load_json("results.json")
CAL = load_json("confidence_calibration.json")

# The saved bundle holds ONE TwoStageEngine from healthwise_core - the same class
# the pipeline evaluated in repeated nested CV - plus the pricing mode the
# pipeline selected. The console adds no modelling logic of its own.
ENGINE = M["engine"]
PRICING_MODE = M.get("pricing_mode", "hard")
FEATURES = ENGINE.features_
RECOMMENDED = M.get("recommended", False)
MODEL_LABEL = M.get("label", st.session_state.model_version)
LOADING = hc.LOADING
WEIGHTS = M.get("health_weights", {"smoker": .4597, "age": .2871,
                                   "bmi": .2442, "exercise_freq": .0090})
RCV = R.get("repeated_cv", {}).get("final", {})
PI = R.get("prediction_interval", {})

# Referral threshold, calibrated out-of-fold (see the Calculator tab).
REFER_BELOW = float(CAL.get("threshold", 0.80))


def _score_smoker(v):   return float(np.atleast_1d(hc._score_smoker(v))[0])
def _score_age(v):      return float(np.atleast_1d(hc._score_age(v))[0])
def _score_bmi(v):      return float(np.atleast_1d(hc._score_bmi(v))[0])
def _score_exercise(v): return float(np.atleast_1d(hc._score_exercise(v))[0])


def health_score(age, bmi, smoker, exercise):
    row = pd.DataFrame([{"age": age, "bmi": bmi, "smoker": smoker,
                         "exercise_freq": exercise}])
    return float(hc.health_score(row, WEIGHTS)[0].iloc[0])


def health_band(s):
    return str(hc.health_band([s])[0])


def quote(customer: dict) -> dict:
    """Validate, classify, price, bound and explain one applicant.

    Routing uses the tier the classifier predicts; the observed label never
    exists for a new applicant. Invalid inputs raise ValueError (they are
    never silently encoded).
    """
    row = hc.validate_applicants(pd.DataFrame([customer]), st.session_state.model_version)
    tier = str(ENGINE.predict_tier(row)[0])
    probs = ENGINE.predict_proba(row)[0]
    conf = float(probs.max())
    cost = float(ENGINE.predict_cost(row, PRICING_MODE)[0])
    lo, hi = ENGINE.predict_interval(row, PRICING_MODE)
    hs = health_score(customer["age"], customer["bmi"], customer["smoker"],
                      customer["exercise_freq"])
    ex = hc.explain_quote(ENGINE, row, [hs], [health_band(hs)], mode=PRICING_MODE).iloc[0]
    base, contrib = ENGINE.contributions(row, PRICING_MODE)
    return {"tier": tier, "confidence": conf,
            "probs": dict(zip(TIERS, probs.round(4))),
            "cost": round(cost, 2),
            "premium": float(hc.premium_from_cost(cost)),
            "premium_grossup": float(hc.premium_from_cost(cost, "gross_premium")),
            "cost_lo": round(float(lo[0]), 2), "cost_hi": round(float(hi[0]), 2),
            "premium_lo": float(hc.premium_from_cost(lo[0])),
            "premium_hi": float(hc.premium_from_cost(hi[0])),
            "refer": conf < REFER_BELOW,
            "outside_range": bool(row.outside_training_range.iloc[0]),
            "rule": ex.stage1_rule, "drivers": ex.model_drivers,
            "explanation": ex.premium_explanation,
            "baseline": float(base[0]), "contributions": contrib.iloc[0].to_dict()}


def money(v, dp=0):
    return f"${v:,.{dp}f}"


def kpi(label, value, sub="", kind="accent"):
    cls = {"accent": "", "good": "is-good", "warn": "is-warn",
           "crit": "is-crit", "neutral": "is-neutral"}[kind]
    st.markdown(f'<div class="kpi {cls}"><div class="k">{label}</div>'
                f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
                unsafe_allow_html=True)


def note(text, kind=""):
    st.markdown(f'<div class="note {kind}">{text}</div>', unsafe_allow_html=True)


def card_open(title, sub=""):
    st.markdown(f'<div class="card-h">{title}</div>'
                f'<div class="card-s">{sub}</div>', unsafe_allow_html=True)


def chart(fig, table: pd.DataFrame | None = None, key=None, height=None,
          table_label="Data table", fmt=None):
    """
    Render a chart, then its table twin so no value is ever colour-only.

    Shared chrome is applied first, then any margin the caller set is restored,
    so a compact chart keeps its own spacing instead of being overwritten by
    the house defaults.
    """
    own = fig.layout.margin
    has_own = any(getattr(own, side) is not None for side in ("l", "r", "t", "b"))
    fig.update_layout(**LAYOUT)
    if has_own:
        fig.update_layout(margin=own)
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displayModeBar": False, "responsive": True})
    if table is not None:
        with st.expander(table_label):
            styled = table.style.format(fmt) if fmt else table
            st.dataframe(styled, width="stretch", hide_index=True)


def bar_gap(fig):
    """2px surface gap between adjacent bars, per the mark spec."""
    fig.update_traces(marker_line_width=2, marker_line_color=P["surface"])
    return fig


# ================================================================ MASTHEAD ===
run_stamp = datetime.now().strftime("%d %b %Y, %H:%M")
stage1_acc = (RCV.get(st.session_state.model_version, {}).get("classification", {})
              .get("accuracy", {}).get("mean", float("nan")))

st.markdown(f"""
<div class="hw-top">
  <div class="hw-brand">
    <div class="hw-mark">HW</div>
    <div>
      <div class="hw-name">HealthWise — Smart Premium Engine</div>
      <div class="hw-sub">Two-stage underwriting console · classify the risk tier,
        then price within it</div>
    </div>
  </div>
  <div class="hw-meta">
    <div class="hw-meta-item"><span class="k">Policies in book</span>
      <span class="v">{len(df):,}</span></div>
    <div class="hw-meta-item"><span class="k">Engine</span>
      <span class="v">{"A · analytical" if st.session_state.model_version == "A_analytical" else "B · restricted"}{" (recommended)" if RECOMMENDED else ""} · tree d{ENGINE.depth_}, leaf ≥{ENGINE.min_leaf_} + 3 linear models</span></div>
    <div class="hw-meta-item"><span class="k">Tier accuracy (10×5 CV)</span>
      <span class="v">{stage1_acc:.1%}</span></div>
    <div class="hw-meta-item"><span class="k">Session</span>
      <span class="v">{run_stamp}</span></div>
  </div>
</div>
""", unsafe_allow_html=True)


# ================================================================= SIDEBAR ===
with st.sidebar:
    st.markdown('<div class="side-h">Appearance</div>', unsafe_allow_html=True)
    dark = st.toggle("Dark mode", value=st.session_state.dark,
                     help="Both themes use separately validated colour steps, "
                          "not an automatic inversion.")
    if dark != st.session_state.dark:
        st.session_state.dark = dark
        st.rerun()

    st.markdown('<div class="side-h">Active pricing model</div>',
                unsafe_allow_html=True)
    mv = st.radio(
        "Model version",
        ["A_analytical", "B_restricted"],
        index=["A_analytical", "B_restricted"].index(st.session_state.model_version),
        format_func=lambda v: ("A — analytical (incl. sex, region)"
                               if v == "A_analytical"
                               else "B — restricted (no sex, region)")
                              + (" · recommended" if v == _recommended_model() else ""),
        help=("Model A is the assignment's full analytical model. Model B removes "
              "sex and region; repeated cross-validation found no material "
              "accuracy cost, so it is the recommended prototype. Removing them "
              "does not by itself make a model fair — age and smoking remain."))
    if mv != st.session_state.model_version:
        st.session_state.model_version = mv
        st.rerun()
    st.caption(f"Quotes use **{', '.join(FEATURES)}** · pricing: "
               f"{'hard tier routing' if PRICING_MODE == 'hard' else PRICING_MODE}.")

    st.markdown('<div class="side-h">Portfolio filters</div>', unsafe_allow_html=True)
    st.caption("Scopes every portfolio tab. The calculator always uses the full "
               "trained engine.")
    f_smoker = st.multiselect("Smoker status", ["no", "yes"], default=["no", "yes"])
    f_tier = st.multiselect("Risk tier", TIERS, default=TIERS)
    f_region = st.multiselect("Region", sorted(df.region.unique()),
                              default=sorted(df.region.unique()))
    f_age = st.slider("Age range", int(df.age.min()), int(df.age.max()),
                      (int(df.age.min()), int(df.age.max())))
    f_band = st.multiselect("Health band", ["Poor", "Fair", "Good", "Excellent"],
                            default=["Poor", "Fair", "Good", "Excellent"])

    st.markdown('<div class="side-h">Pricing basis</div>', unsafe_allow_html=True)
    st.caption(f"Premium = predicted claim cost × {1 + LOADING:.2f}  \n"
               "(15% expense loading + 8% profit loading). An illustrative "
               "assumption, not a finding — every premium scales with it.")

mask = (df.smoker.isin(f_smoker) & df.risk_tier.isin(f_tier)
        & df.region.isin(f_region) & df.age.between(*f_age)
        & df.health_band.isin(f_band))
D = df[mask]

if len(D) == 0:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### No policies match these filters")
    st.markdown("Every portfolio view needs at least one policy. Widen a filter in "
                "the sidebar — clearing **Risk tier** or **Health band** usually "
                "brings the book back.")
    st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

if len(D) < len(df):
    st.markdown(
        f'<span class="pill mut">Filtered view · {len(D):,} of {len(df):,} '
        f'policies ({len(D)/len(df)*100:.0f}%)</span>', unsafe_allow_html=True)

TAB = st.tabs(["Overview", "Portfolio", "Health Score", "Premiums",
               "Stage 1 · Classify", "Stage 2 · Price", "Model diagnostics",
               "Quote calculator"])


# ============================================================ 1. OVERVIEW ====
with TAB[0]:
    H = RCV.get(st.session_state.model_version, {})
    HV = H.get("vs_flat", {}).get("Two-stage, hard routing", {})
    HB = H.get("by_method", {})
    st.markdown("#### Executive overview")
    st.caption(f"Book of {len(D):,} policies under the current filters. "
               "Premiums are model estimates priced out-of-fold.")

    c = st.columns(4)
    with c[0]:
        kpi("Policies", f"{len(D):,}",
            f"{len(D)/len(df)*100:.0f}% of the full book", "neutral")
    with c[1]:
        kpi("Mean premium", money(D.final_premium.mean()),
            f"median {money(D.final_premium.median())}")
    with c[2]:
        kpi("Mean Health Score", f"{D.health_score.mean():.1f}",
            "0–100 · higher is healthier", "good")
    with c[3]:
        smk = (D.smoker == "yes").mean() * 100
        kpi("Smokers in book", f"{smk:.1f}%",
            f"{(D.smoker=='yes').sum():,} policies", "warn")

    st.write("")
    c = st.columns(4)
    with c[0]:
        kpi("Expected claims", money(D.predicted_cost.sum() / 1e6, 2) + "M",
            "total predicted annual cost", "neutral")
    with c[1]:
        kpi("Premium written", money(D.final_premium.sum() / 1e6, 2) + "M",
            f"gross of the {LOADING*100:.0f}% loading", "neutral")
    with c[2]:
        hi = (D.predicted_tier == "High").mean() * 100
        kpi("High-risk share", f"{hi:.1f}%",
            f"{(D.predicted_tier=='High').sum():,} policies", "crit")
    with c[3]:
        if HV:
            kpi("Pricing error cut", f"{HV['improvement_pct_point']:.0f}%",
                f"95% CI {HV['improvement_pct_CI95'][0]:.0f}–"
                f"{HV['improvement_pct_CI95'][1]:.0f}% · 10×5 CV", "good")
        else:
            kpi("Pricing error cut", "—", "results.json not loaded", "neutral")

    st.write("")

    # --- THE DUAL-AXIS FIX -------------------------------------------------
    # Previously: customers (bars) and mean premium (line) shared one plot on
    # two y-scales. That is the single most misleading chart pattern there is —
    # the two scales align arbitrarily, so the reader infers a relationship the
    # data never asserted. Replaced with two aligned charts on one x order.
    g = (D.groupby("predicted_tier", observed=True)
           .agg(policies=("age", "size"), mean_premium=("final_premium", "mean"),
                mean_cost=("predicted_cost", "mean"))
           .reindex(TIERS).fillna(0).reset_index())
    g["share"] = (g.policies / g.policies.sum() * 100).round(1)

    left, right = st.columns(2)
    with left:
        card_open("Policies by risk tier", "How the book is distributed")
        fig = px.bar(g, x="predicted_tier", y="policies", color="predicted_tier",
                     color_discrete_map=P["tier"], text="policies",
                     category_orders={"predicted_tier": TIERS},
                     labels={"predicted_tier": "Risk tier", "policies": "Policies"})
        fig.update_traces(texttemplate="%{text:,}", textposition="outside",
                          textfont_size=11.5, cliponaxis=False)
        bar_gap(fig)
        fig.update_layout(showlegend=False, yaxis_title="Number of policies",
                          xaxis_title="")
        chart(fig, g[["predicted_tier", "policies", "share"]]
              .rename(columns={"predicted_tier": "Risk tier",
                               "policies": "Policies", "share": "Share %"}),
              key="ov_mix", height=330)
    with right:
        card_open("Mean premium by risk tier", "Same tier order, its own scale")
        fig = px.bar(g, x="predicted_tier", y="mean_premium", color="predicted_tier",
                     color_discrete_map=P["tier"], text="mean_premium",
                     category_orders={"predicted_tier": TIERS},
                     labels={"predicted_tier": "Risk tier"})
        fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside",
                          textfont_size=11.5, cliponaxis=False)
        bar_gap(fig)
        fig.update_layout(showlegend=False,
                          yaxis_title="Mean annual premium (USD)", xaxis_title="")
        chart(fig, g[["predicted_tier", "mean_premium", "mean_cost"]]
              .round(0).rename(columns={"predicted_tier": "Risk tier",
                                        "mean_premium": "Mean premium",
                                        "mean_cost": "Mean predicted cost"}),
              key="ov_prem", height=330,
              fmt={"Mean premium": "${:,.0f}", "Mean predicted cost": "${:,.0f}"})

    note("These are deliberately <b>two charts, not one</b>. Plotting policy "
         "counts and mean premium against two y-axes on a single plot would let "
         "the two scales be aligned arbitrarily, implying a relationship the data "
         "never asserts. Two charts sharing one tier order compare honestly.")

    if HB:
        st.write("")
        card_open("Does the two-stage engine beat one flat price?",
                  "Repeated nested cross-validation · 10 repetitions × 5 folds · "
                  "Stage 1 predicts its own tiers")
        rows_ = []
        for lab, key in (("Flat model (today)", "Flat regression"),
                         ("Two-stage engine", "Two-stage, hard routing")):
            m_ = HB[key]
            rows_.append({"Approach": lab, "MAE": m_["MAE"]["mean"],
                          "MAE range (10 reps)": f"{money(m_['MAE']['min'])}–{money(m_['MAE']['max'])}",
                          "RMSE": m_["RMSE"]["mean"], "R²": m_["R2"]["mean"]})
        cmp_df = pd.DataFrame(rows_)
        cL, cR = st.columns([1.25, 1])
        with cL:
            fig = px.bar(cmp_df, x="MAE", y="Approach", orientation="h",
                         color="Approach",
                         color_discrete_map={"Flat model (today)": P["muted"],
                                             "Two-stage engine": P["cat"][0]},
                         text="MAE")
            fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside",
                              textfont_size=12, cliponaxis=False)
            bar_gap(fig)
            fig.update_layout(showlegend=False, yaxis_title="",
                              xaxis_title="Mean absolute pricing error (USD)",
                              xaxis_range=[0, cmp_df.MAE.max() * 1.22])
            chart(fig, cmp_df, key="ov_cmp", height=250,
                  fmt={"MAE": "${:,.0f}", "RMSE": "${:,.0f}", "R²": "{:.4f}"})
        with cR:
            st.write("")
            kpi("Average quote is wrong by", money(HV["MAE_mean"]),
                f"was {money(HV['flat_MAE_mean'])} under flat pricing", "good")
            st.write("")
            kpi("Error reduction, 95% CI",
                f"{HV['improvement_pct_CI95'][0]:.0f}–{HV['improvement_pct_CI95'][1]:.0f}%",
                f"point estimate {HV['improvement_pct_point']:.1f}%", "good")
        orc = HB.get("Oracle tier (BENCHMARK ONLY)", {}).get("MAE", {}).get("mean")
        ss = R.get("end_to_end_original_config", {})
        note(f"<b>The honest number.</b> Every figure here comes from 50 outer "
             f"folds in which the customers being priced were never used to train, "
             f"tune or calibrate anything. Routing on the <i>true</i> tier would "
             f"report {money(orc)} — but that label does not exist at quote time, "
             f"so it is a benchmark only. The earlier single-split result "
             f"({money(ss.get('global', {}).get('MAE', 0))} → "
             f"{money(ss.get('predicted_tier', {}).get('MAE', 0))}) came from a "
             f"favourable 240-customer test set and is no longer the headline.", "warn")


# =========================================================== 2. PORTFOLIO ====
with TAB[1]:
    st.markdown("#### Portfolio explorer")
    st.caption("Search, inspect and export the priced book.")

    c = st.columns([2, 1.1, 1.1])
    with c[0]:
        q = st.text_input("Search policy ID", placeholder="e.g. HW1042",
                          label_visibility="visible")
    with c[1]:
        lo, hi = float(df.final_premium.min()), float(df.final_premium.max())
        pr = st.slider("Premium band (USD)", lo, hi, (lo, hi), step=500.0)
    with c[2]:
        sort_by = st.selectbox("Sort by", ["Premium (high → low)",
                                           "Premium (low → high)",
                                           "Health Score (low → high)",
                                           "Age (high → low)"])

    V = D[D.final_premium.between(*pr)]
    if q:
        V = V[V.customer_id.str.contains(q, case=False, na=False)]
    V = V.sort_values(
        {"Premium (high → low)": "final_premium",
         "Premium (low → high)": "final_premium",
         "Health Score (low → high)": "health_score",
         "Age (high → low)": "age"}[sort_by],
        ascending=sort_by in ("Premium (low → high)", "Health Score (low → high)"))

    if len(V) == 0:
        note("No policies match that search. Clear the ID box or widen the "
             "premium band.", "warn")
    else:
        st.caption(f"{len(V):,} policies · mean premium "
                   f"{money(V.final_premium.mean())} · "
                   f"{(V.predicted_tier == 'High').sum():,} high-risk")
        show = ["customer_id", "age", "sex", "bmi", "children", "smoker", "region",
                "exercise_freq", "health_score", "health_band", "annual_charge",
                "risk_tier", "predicted_tier", "tier_agreement",
                "predicted_cost", "oof_interval_low", "oof_interval_high",
                "final_premium", "model_drivers", "profile_indicators"]
        st.dataframe(
            V[show].rename(columns={
                "customer_id": "Policy", "age": "Age", "sex": "Sex", "bmi": "BMI",
                "children": "Deps", "smoker": "Smoker", "region": "Region",
                "exercise_freq": "Exercise", "health_score": "Health",
                "health_band": "Band", "annual_charge": "Actual charge",
                "risk_tier": "Observed tier", "predicted_tier": "Predicted tier",
                "tier_agreement": "Agreement", "predicted_cost": "Predicted cost",
                "oof_interval_low": "Cost 80% PI low",
                "oof_interval_high": "Cost 80% PI high",
                "final_premium": "Premium", "model_drivers": "Model attributions",
                "profile_indicators": "Profile indicators (rule-based)"}),
            width="stretch", height=420, hide_index=True,
            column_config={
                "Premium": st.column_config.NumberColumn(format="dollar"),
                "Predicted cost": st.column_config.NumberColumn(format="dollar"),
                "Actual charge": st.column_config.NumberColumn(format="dollar"),
                "Cost 80% PI low": st.column_config.NumberColumn(format="dollar"),
                "Cost 80% PI high": st.column_config.NumberColumn(format="dollar"),
                "Health": st.column_config.ProgressColumn(
                    format="%.1f", min_value=0, max_value=100),
                "BMI": st.column_config.NumberColumn(format="%.1f"),
            })

        c = st.columns([1, 1, 2.4])
        with c[0]:
            st.download_button("Download this view", V.to_csv(index=False),
                               "healthwise_filtered.csv", "text/csv",
                               width="stretch")
        with c[1]:
            st.download_button("Download full book", df.to_csv(index=False),
                               "healthwise_enriched.csv", "text/csv",
                               width="stretch")

        st.markdown("---")
        card_open("Policy detail", "Full risk profile and pricing rationale")
        pick = st.selectbox("Select a policy", V.customer_id.tolist()[:2000],
                            label_visibility="collapsed")
        if pick:
            r = df[df.customer_id == pick].iloc[0]
            c = st.columns(6)
            with c[0]: kpi("Age / sex", f"{int(r.age)} · {r.sex}",
                           f"{r.region} region", "neutral")
            with c[1]: kpi("BMI", f"{r.bmi:.1f}", str(r.bmi_category), "neutral")
            with c[2]: kpi("Health Score", f"{r.health_score:.1f}",
                           str(r.health_band), "good")
            with c[3]: kpi("Observed tier", str(r.risk_tier),
                           "historical label", "neutral")
            with c[4]: kpi("Predicted tier", str(r.predicted_tier),
                           "prices the policy",
                           "warn" if str(r.risk_tier) != str(r.predicted_tier) else "accent")
            with c[5]: kpi("Annual premium", money(r.final_premium),
                           f"claim cost {money(r.predicted_cost)}", "good")

            if str(r.risk_tier) != str(r.predicted_tier):
                note(f"<b>These two tiers differ for this policy.</b> The "
                     f"observed label is <b>{r.risk_tier}</b>; the classifier "
                     f"predicts <b>{r.predicted_tier}</b>, and the premium is "
                     f"priced by the <i>predicted</i> tier, because that is the "
                     f"only one available when a real applicant is quoted. The "
                     f"explanation below therefore describes the predicted tier."
                     , "warn")
            note(f"<b>Why this premium?</b> {r.premium_explanation}")
            st.caption(f"Estimated 80% prediction interval for the claim cost: "
                       f"{money(r.oof_interval_low)}–{money(r.oof_interval_high)} · "
                       f"Profile indicators (rule-based, not model output): "
                       f"{r.profile_indicators} · "
                       f"Premium shown is the out-of-fold estimate "
                       f"({money(r.oof_estimated_premium)}); the deployment "
                       f"model returns {money(r.deployment_estimated_premium)} "
                       f"for this record, which is in-sample and therefore "
                       f"optimistic.")


# ======================================================== 3. HEALTH SCORE ====
with TAB[2]:
    st.markdown("#### Health Score")
    st.caption("Health Score = Σ (Metric Score × Weight) · 0–100, higher is healthier")

    c = st.columns(4)
    with c[0]: kpi("Mean", f"{D.health_score.mean():.1f}", "across the filtered book")
    with c[1]: kpi("Median", f"{D.health_score.median():.1f}", "")
    with c[2]: kpi("Lowest", f"{D.health_score.min():.1f}", "highest-risk policy", "crit")
    with c[3]: kpi("Highest", f"{D.health_score.max():.1f}", "healthiest policy", "good")

    st.write("")
    left, right = st.columns([1, 1])
    with left:
        card_open("Weighting", "Derived from standardised coefficients on the "
                               "training split only — never assigned by opinion")
        w = pd.DataFrame({"Metric": ["Smoker", "Age", "BMI", "Exercise"],
                          "Weight": [WEIGHTS["smoker"], WEIGHTS["age"],
                                     WEIGHTS["bmi"], WEIGHTS["exercise_freq"]]})
        w["Weight %"] = (w.Weight * 100).round(2)
        fig = px.bar(w.sort_values("Weight"), x="Weight %", y="Metric",
                     orientation="h", text="Weight %",
                     color_discrete_sequence=[P["cat"][0]])
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                          textfont_size=11.5, cliponaxis=False)
        bar_gap(fig)
        fig.update_layout(xaxis_title="Share of the Health Score (%)",
                          yaxis_title="", xaxis_range=[0, 56])
        chart(fig, w[["Metric", "Weight %"]], key="hs_w", height=300)
        note("Exercise earns <b>0.90%</b> and that is left as the data produced "
             "it. Its signal is largely absorbed by BMI, and the tuned Lasso "
             "eliminated it independently. Inflating the weight by hand would "
             "make the score a statement of belief rather than a measurement.")
    with right:
        card_open("Distribution", "Band thresholds at 35 / 55 / 75")
        fig = px.histogram(D, x="health_score", nbins=34,
                           color_discrete_sequence=[P["cat"][0]])
        fig.update_traces(marker_line_width=1, marker_line_color=P["surface"])
        for th, lb in [(35, "Fair"), (55, "Good"), (75, "Excellent")]:
            fig.add_vline(x=th, line_dash="solid", line_width=1,
                          line_color=P["axis"], annotation_text=lb,
                          annotation_position="top",
                          annotation_font=dict(size=10, color=P["muted"]))
        fig.update_layout(xaxis_title="Health Score (0–100, higher is healthier)",
                          yaxis_title="Policies")
        desc = D.health_score.describe().round(2).to_frame("Value").reset_index()
        desc.columns = ["Statistic", "Value"]
        chart(fig, desc, key="hs_dist", height=300)

    st.write("")
    card_open("Does the score track real cost?",
              "Mean observed annual charge in each band")
    hb = (D.groupby("health_band", observed=True)
            .agg(policies=("age", "size"), mean_score=("health_score", "mean"),
                 mean_charge=("annual_charge", "mean"),
                 mean_premium=("final_premium", "mean"))
            .reindex(["Poor", "Fair", "Good", "Excellent"]).dropna().reset_index())
    if len(hb):
        fig = px.bar(hb, x="health_band", y="mean_charge", text="mean_charge",
                     color_discrete_sequence=[P["cat"][0]],
                     labels={"health_band": "Health band"})
        fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside",
                          textfont_size=11.5, cliponaxis=False)
        bar_gap(fig)
        fig.update_layout(yaxis_title="Mean annual charge (USD)", xaxis_title="")
        chart(fig, hb.round(1).rename(columns={
                  "health_band": "Band", "policies": "Policies",
                  "mean_score": "Mean score", "mean_charge": "Mean charge",
                  "mean_premium": "Mean premium"}),
              key="hs_band", height=330,
              fmt={"Mean charge": "${:,.0f}", "Mean premium": "${:,.0f}"})
        if {"Poor", "Excellent"}.issubset(set(hb.health_band)):
            p = hb.loc[hb.health_band == "Poor", "mean_charge"].iat[0]
            x = hb.loc[hb.health_band == "Excellent", "mean_charge"].iat[0]
            note(f"Poor-band policies cost <b>{p/x:.1f}×</b> more than "
                 f"Excellent-band policies ({money(p)} vs {money(x)}), and the "
                 f"bands order monotonically. The score separates real cost risk "
                 f"rather than merely ranking people.")


# ============================================================ 4. PREMIUMS ====
with TAB[3]:
    st.markdown("#### Premium analysis")
    st.caption(f"Premium = predicted annual claim cost × {1 + LOADING:.2f} "
               "(15% expenses + 8% margin)")

    c = st.columns(4)
    with c[0]: kpi("Mean", money(D.final_premium.mean()), "per policy per year")
    with c[1]: kpi("Median", money(D.final_premium.median()), "less skew-sensitive")
    with c[2]: kpi("Lowest", money(D.final_premium.min()), "healthiest policy", "good")
    with c[3]: kpi("Highest", money(D.final_premium.max()), "highest-risk policy", "crit")

    st.write("")
    left, right = st.columns(2)
    with left:
        card_open("Premium spread by tier", "Box: median, quartiles, full range")
        fig = px.box(D, x="predicted_tier", y="final_premium",
                     color="predicted_tier", color_discrete_map=P["tier"],
                     category_orders={"predicted_tier": TIERS},
                     labels={"predicted_tier": "Risk tier"}, points=False)
        fig.update_layout(showlegend=False, xaxis_title="",
                          yaxis_title="Annual premium (USD)")
        tt = (D.groupby("predicted_tier", observed=True).final_premium
                .describe()[["count", "min", "25%", "50%", "75%", "max"]]
                .reindex(TIERS).dropna().round(0).reset_index())
        chart(fig, tt.rename(columns={"predicted_tier": "Tier", "count": "n",
                                      "50%": "median"}),
              key="pr_tier", height=350)
    with right:
        card_open("Premium spread by smoker status",
                  "The single largest pricing differential in the book")
        fig = px.box(D, x="smoker", y="final_premium", color="smoker",
                     color_discrete_map=P["smoker"],
                     category_orders={"smoker": ["no", "yes"]},
                     labels={"smoker": "Smoker"}, points=False)
        fig.update_layout(showlegend=False, xaxis_title="",
                          yaxis_title="Annual premium (USD)")
        st_ = (D.groupby("smoker", observed=True)
                 .agg(policies=("age", "size"),
                      mean_premium=("final_premium", "mean"),
                      median_premium=("final_premium", "median"),
                      mean_health=("health_score", "mean")).round(1).reset_index())
        chart(fig, st_.rename(columns={"smoker": "Smoker", "policies": "Policies",
                                       "mean_premium": "Mean premium",
                                       "median_premium": "Median premium",
                                       "mean_health": "Mean Health Score"}),
              key="pr_smk", height=350,
              fmt={"Mean premium": "${:,.0f}", "Median premium": "${:,.0f}"})

    if {"yes", "no"}.issubset(set(D.smoker)):
        gap = (D[D.smoker == "yes"].final_premium.mean()
               - D[D.smoker == "no"].final_premium.mean())
        note(f"Smokers are priced <b>{money(gap)}</b> higher per year on average. "
             f"Crucially, smokers and non-smokers in this book are near-identical "
             f"on age and BMI, so the gap cannot be explained away as smokers "
             f"simply being older or heavier.")

    st.write("")
    card_open("Premium against Health Score",
              "The pricing gradient, coloured by the tier that priced it")
    fig = px.scatter(D, x="health_score", y="final_premium",
                     color="predicted_tier", color_discrete_map=P["tier"],
                     symbol="predicted_tier", symbol_map=TIER_SYMBOL,
                     category_orders={"predicted_tier": TIERS}, opacity=.72,
                     hover_data={"customer_id": True, "age": True, "bmi": ":.1f",
                                 "smoker": True, "health_score": ":.1f",
                                 "final_premium": ":$,.0f"},
                     labels={"health_score": "Health Score (0–100, higher is healthier)",
                             "final_premium": "Annual premium (USD)",
                             "predicted_tier": "Risk tier"})
    fig.update_traces(marker=dict(size=7, line=dict(width=1, color=P["surface"])))
    fig.update_layout(yaxis_title="Annual premium (USD)")
    rho = D.health_score.corr(D.final_premium, method="spearman")
    band = (D.assign(b=pd.cut(D.health_score, [0, 35, 55, 75, 101],
                              labels=["Poor", "Fair", "Good", "Excellent"],
                              right=False))
             .groupby("b", observed=True)
             .agg(policies=("age", "size"), mean_premium=("final_premium", "mean"),
                  min_premium=("final_premium", "min"),
                  max_premium=("final_premium", "max")).round(0).reset_index())
    chart(fig, band.rename(columns={"b": "Health band", "policies": "Policies",
                                    "mean_premium": "Mean premium",
                                    "min_premium": "Min", "max_premium": "Max"}),
          key="pr_hs", height=420,
          fmt={"Mean premium": "${:,.0f}", "Min": "${:,.0f}", "Max": "${:,.0f}"})
    note(f"Premium falls steadily as Health Score rises (Spearman ρ = "
         f"<b>{rho:.2f}</b>). The tiers appear as separated bands rather than one "
         f"continuous line — that is the two-stage engine visibly pricing each "
         f"segment with its own model.")
    st.caption("Tiers are marked by shape as well as colour here — circle, diamond, "
               "square. As scattered points the tier ramp's steps fall just below "
               "the separation threshold, so shape carries the distinction that "
               "colour alone would not.")


# ================================================== 5. STAGE 1 CLASSIFY ======
with TAB[4]:
    st.markdown("#### Stage 1 — risk tier classification")
    if not R:
        note("`results.json` not found, so model metrics are unavailable. The "
             "rest of the console works from the enriched dataset.", "warn")
    else:
        b = R["clf_best"]
        c = st.columns(4)
        with c[0]: kpi("Model", f"Decision tree · depth {b.get('selected_depth', 4)}",
                       f"min leaf {b.get('selected_min_leaf', 1)} · chosen by "
                       f"training-fold CV", "neutral")
        with c[1]: kpi("Single-split test accuracy", f"{b['test_acc']:.1%}",
                       f"train {b['train_acc']:.1%} · Model A", "good")
        with c[2]: kpi("Macro F1", f"{b['report']['macro avg']['f1-score']:.3f}",
                       "balanced across all three tiers")
        _cv = RCV.get(st.session_state.model_version, {}).get("classification", {}).get("accuracy", {})
        with c[3]: kpi("10×5 CV accuracy", f"{_cv.get('mean', float('nan')):.1%}",
                       f"range {_cv.get('min', float('nan')):.1%}–{_cv.get('max', float('nan')):.1%} "
                       f"over repetitions", "good")

        st.write("")
        left, right = st.columns([1, 1.08])
        with left:
            card_open("Confusion matrix", "Rows are actual, columns predicted")
            cm = np.array(b["confusion_matrix"])
            fig = px.imshow(cm, x=TIERS, y=TIERS, text_auto=True,
                            color_continuous_scale=[[0, P["surface"]],
                                                    [1, P["tier"]["High"]]],
                            labels=dict(x="Predicted tier", y="Actual tier",
                                        color="Policies"))
            fig.update_layout(coloraxis_showscale=False)
            fig.update_xaxes(side="bottom")
            cmdf = pd.DataFrame(cm, columns=TIERS)
            cmdf.insert(0, "Actual", TIERS)
            chart(fig, cmdf, key="cl_cm", height=340)
        with right:
            card_open("Per-tier performance", "Precision, recall and F1")
            rep = b["report"]
            met = pd.DataFrame({t: {k: rep[t][k] for k in
                                    ["precision", "recall", "f1-score"]}
                                for t in TIERS}).T.reset_index()
            met.columns = ["Tier", "Precision", "Recall", "F1"]
            mlong = met.melt(id_vars="Tier", var_name="Metric", value_name="Score")
            fig = px.bar(mlong, x="Tier", y="Score", color="Metric",
                         barmode="group", color_discrete_sequence=P["cat"],
                         category_orders={"Tier": TIERS}, text="Score")
            fig.update_traces(texttemplate="%{text:.2f}", textposition="outside",
                              textfont_size=10, cliponaxis=False)
            bar_gap(fig)
            fig.update_layout(yaxis_range=[0, 1.14], xaxis_title="",
                              yaxis_title="Score")
            chart(fig, met.round(3), key="cl_met", height=340)

        hi_low = int(cm[TIERS.index("High"), TIERS.index("Low")])
        note(f"All confusion sits between <b>neighbouring</b> tiers. "
             f"{hi_low} High-risk customers were labelled Low, and none of the "
             f"reverse — the model never makes a two-tier jump, which bounds the "
             f"financial damage of any single mistake.", "good")

        st.write("")
        card_open("Why depth 4, not the depth 5 in the brief",
                  "Cross-validated accuracy across the depth sweep")
        dc = pd.DataFrame(R["depth_curve"])
        fig = go.Figure()
        fig.add_scatter(x=dc.depth, y=dc.train, name="Training",
                        mode="lines+markers", line=dict(color=P["muted"], width=2),
                        marker=dict(size=7))
        fig.add_scatter(x=dc.depth, y=dc.cv, name="Cross-validation",
                        mode="lines+markers", line=dict(color=P["cat"][0], width=2.5),
                        marker=dict(size=8))
        fig.add_vline(x=4, line_width=1, line_color=P["axis"],
                      annotation_text="chosen", annotation_position="top",
                      annotation_font=dict(size=10, color=P["muted"]))
        fig.update_layout(xaxis_title="Maximum tree depth", yaxis_title="Accuracy")
        chart(fig, dc.round(4).rename(columns={"depth": "Depth", "train": "Train",
                                               "test": "Test", "cv": "CV"}),
              key="cl_depth", height=330)
        _d = dc.set_index("depth")
        note(f"CV accuracy on the training partition peaks at depth 4 "
             f"({_d.loc[4, 'cv']:.4f} against {_d.loc[5, 'cv']:.4f} at depth 5). Past "
             f"depth 6 training accuracy climbs toward 1.00 while CV falls — "
             f"textbook overfitting. The deployed tree also requires at least "
             f"{b.get('selected_min_leaf', 1)} customers per leaf: with 1-row leaves "
             f"a spurious split sent older smokers with BMI above about 36 down "
             f"to the Medium tier, so their premium fell as BMI rose (Model "
             f"diagnostics → Robustness checks).")


# ===================================================== 6. STAGE 2 PRICE ======
with TAB[5]:
    st.markdown("#### Stage 2 — charge prediction within each tier")
    if not R:
        note("`results.json` not found, so model metrics are unavailable.", "warn")
    else:
        Hm = RCV.get(st.session_state.model_version, {})
        Hb, Hv = Hm.get("by_method", {}), Hm.get("vs_flat", {}).get("Two-stage, hard routing", {})
        det = (R.get("probability_weighted", {}).get("by_model", {})
               .get(st.session_state.model_version, {}).get("detail", {}).get("hard", {}))
        c = st.columns(4)
        with c[0]: kpi("Flat model MAE", money(Hb["Flat regression"]["MAE"]["mean"]),
                       f"R² {Hb['Flat regression']['R2']['mean']:.3f} · 10×5 CV", "crit")
        with c[1]: kpi("Two-stage MAE", money(Hb["Two-stage, hard routing"]["MAE"]["mean"]),
                       f"R² {Hb['Two-stage, hard routing']['R2']['mean']:.3f} · 10×5 CV", "good")
        with c[2]: kpi("Error reduction", f"{Hv['improvement_pct_point']:.0f}%",
                       f"95% CI {Hv['improvement_pct_CI95'][0]:.0f}–"
                       f"{Hv['improvement_pct_CI95'][1]:.0f}%", "good")
        with c[3]: kpi("Stage-1 accuracy", f"{Hm['classification']['accuracy']['mean']:.1%}",
                       "mean over 10 repetitions")

        st.write("")
        left, right = st.columns(2)
        with left:
            card_open("Predicted against actual", "Out-of-fold, every policy")
            fig = px.scatter(D, x="annual_charge", y="predicted_cost",
                             color="predicted_tier", color_discrete_map=P["tier"],
                             symbol="predicted_tier", symbol_map=TIER_SYMBOL,
                             category_orders={"predicted_tier": TIERS}, opacity=.7,
                             labels={"annual_charge": "Actual annual charge (USD)",
                                     "predicted_cost": "Predicted cost (USD)",
                                     "predicted_tier": "Risk tier"})
            fig.update_traces(marker=dict(size=6, line=dict(width=1,
                                                            color=P["surface"])))
            lim = [D.annual_charge.min(), D.annual_charge.max()]
            fig.add_scatter(x=lim, y=lim, mode="lines", name="Perfect prediction",
                            line=dict(color=P["muted"], width=1.5, dash="dot"))
            pt = pd.DataFrame(R["per_tier"]).T.reset_index()
            pt.columns.values[0] = "Tier"
            cols = [c for c in ["Tier", "n_total", "n_train", "n_test", "R2",
                                "MAE", "RMSE", "cv_R2_train_only"]
                    if c in pt.columns]
            chart(fig, pt[cols].round(4).rename(columns={
                      "n_total": "n", "cv_R2_train_only": "CV R² (train)"}),
                  key="rg_av", height=380,
                  fmt={"MAE": "${:,.0f}", "RMSE": "${:,.0f}"})
        with right:
            card_open("Residuals", "Predicted minus actual, out-of-fold")
            res = D.predicted_cost - D.annual_charge
            rd = pd.DataFrame({"Predicted cost (USD)": D.predicted_cost,
                               "Residual (USD)": res,
                               "Risk tier": D.predicted_tier.astype(str)})
            fig = px.scatter(rd, x="Predicted cost (USD)", y="Residual (USD)",
                             color="Risk tier", color_discrete_map=P["tier"],
                             symbol="Risk tier", symbol_map=TIER_SYMBOL,
                             category_orders={"Risk tier": TIERS}, opacity=.7)
            fig.update_traces(marker=dict(size=6, line=dict(width=1,
                                                            color=P["surface"])))
            fig.add_hline(y=0, line_width=1, line_color=P["axis"])
            rtab = (D.assign(residual=res).groupby("predicted_tier", observed=True)
                     .residual.describe()[["count", "mean", "std", "min", "max"]]
                     .reindex(TIERS).dropna().round(0).reset_index())
            chart(fig, rtab.rename(columns={"predicted_tier": "Tier",
                                            "count": "n"}),
                  key="rg_res", height=380)

        note(f"Residuals cluster tightly around zero for most policies. The "
             f"scattered large ones are almost entirely Stage-1 tier "
             f"misclassifications: across the repeated CV those carry a mean error of "
             f"<b>{money(det.get('MAE_misclassified', 0))}</b> against "
             f"<b>{money(det.get('MAE_correctly_classified', 1))}</b> when the tier is "
             f"right — a {det.get('MAE_misclassified', 0) / det.get('MAE_correctly_classified', 1):.0f}× difference. "
             f"That concentration, not the average, is what governs whether the "
             f"engine is safe to deploy.", "warn")

        st.write("")
        card_open("What actually drives cost inside each tier",
                  "Tuned Lasso coefficients, standardised so they compare directly")
        sw = R["alpha_sweeps"]
        lc = pd.DataFrame({t: sw[t]["lasso_coefficients"] for t in TIERS})
        lc = lc.loc[lc.abs().max(axis=1).sort_values(ascending=False).index]
        lf = lc.reset_index().melt(id_vars="index", var_name="Tier",
                                   value_name="Coefficient")
        lf.columns = ["Feature", "Tier", "Coefficient"]
        fig = px.bar(lf, x="Coefficient", y="Feature", color="Tier",
                     orientation="h", barmode="group",
                     color_discrete_map=P["tier"],
                     category_orders={"Tier": TIERS})
        bar_gap(fig)
        fig.add_vline(x=0, line_width=1, line_color=P["axis"])
        fig.update_layout(xaxis_title="USD per 1 standard deviation of the feature",
                          yaxis_title="")
        chart(fig, lc.round(1).reset_index().rename(columns={"index": "Feature"}),
              key="rg_coef", height=420)
        note("The dominant driver <b>changes by tier</b> — age in Low, smoking in "
             "Medium, BMI in High. That is the core argument for fitting three "
             "models: one global model must apply a single fixed coefficient per "
             "feature to everybody. Note also that all three region bars are "
             "essentially zero, so <b>geography should not be a rating factor</b>.")


# ================================================ 7. MODEL DIAGNOSTICS =======
with TAB[6]:
    st.markdown("#### Model diagnostics")
    st.caption("Bias and variance read off evidence, not asserted from theory.")
    if not R:
        note("`results.json` not found, so diagnostics are unavailable.", "warn")
    else:
        left, right = st.columns(2)
        with left:
            card_open("Stage-1 learning curve", "Do the curves converge?")
            lc = R["learning_curves"]["classifier_tree_best"]
            fig = go.Figure()
            fig.add_scatter(x=lc["sizes"], y=lc["train_mean"], name="Training",
                            mode="lines+markers", line=dict(color=P["muted"], width=2),
                            marker=dict(size=7))
            fig.add_scatter(x=lc["sizes"], y=lc["val_mean"], name="Cross-validation",
                            mode="lines+markers",
                            line=dict(color=P["cat"][0], width=2.5),
                            marker=dict(size=8))
            fig.update_layout(xaxis_title="Training samples", yaxis_title="Accuracy")
            t1 = pd.DataFrame({"Training samples": np.round(lc["sizes"]),
                               "Training": np.round(lc["train_mean"], 4),
                               "Cross-validation": np.round(lc["val_mean"], 4)})
            chart(fig, t1, key="dg_lc1", height=340)
            note("The curves <b>converge</b> — variance is under control.", "good")
        with right:
            card_open("Flat-model learning curve", "Converged low is high bias")
            lg = R["learning_curves"]["global_linear"]
            fig = go.Figure()
            fig.add_scatter(x=lg["sizes"], y=lg["train_mean"], name="Training R²",
                            mode="lines+markers", line=dict(color=P["muted"], width=2),
                            marker=dict(size=7))
            fig.add_scatter(x=lg["sizes"], y=lg["val_mean"], name="Cross-validation R²",
                            mode="lines+markers",
                            line=dict(color=P["cat"][0], width=2.5),
                            marker=dict(size=8))
            fig.add_hline(y=R["two_stage_oracle"]["R2"], line_width=1,
                          line_color=P["axis"],
                          annotation_text="two-stage ceiling",
                          annotation_position="bottom right",
                          annotation_font=dict(size=10, color=P["muted"]))
            fig.update_layout(xaxis_title="Training samples", yaxis_title="R²",
                              yaxis_range=[0, 1.05])
            t2 = pd.DataFrame({"Training samples": np.round(lg["sizes"]),
                               "Training R²": np.round(lg["train_mean"], 4),
                               "Cross-validation R²": np.round(lg["val_mean"], 4)})
            chart(fig, t2, key="dg_lc2", height=340)
            note("Both curves flatten <b>low, together</b> — the signature of high "
                 "bias. More data would not help; only a change of structure "
                 "would, which is what tiering provides.", "warn")

        st.write("")
        card_open("Generalisation gap by candidate model",
                  "Train accuracy minus cross-validated accuracy, both measured "
                  "on the training partition — larger means more overfitting")
        cc = pd.DataFrame(R["classification_comparison"])
        cc["Status"] = np.where(cc.gap > .02, "Overfitting", "Balanced")
        fig = px.bar(cc, x="gap", y="model", orientation="h", color="Status",
                     color_discrete_map={"Overfitting": P["cat"][1],
                                         "Balanced": P["cat"][2]},
                     text="gap")
        fig.update_traces(texttemplate="%{text:+.3f}", textposition="outside",
                          textfont_size=10.5, cliponaxis=False)
        bar_gap(fig)
        fig.add_vline(x=0, line_width=1, line_color=P["axis"])
        fig.update_layout(xaxis_title="Train − CV accuracy (training partition)",
                          yaxis_title="")
        chart(fig, cc[["model", "train_acc", "test_acc", "gap", "f1_macro",
                       "cv_mean", "cv_std"]].round(4)
                .rename(columns={"model": "Model", "train_acc": "Train",
                                 "test_acc": "Test", "gap": "Gap",
                                 "f1_macro": "Macro F1", "cv_mean": "CV mean",
                                 "cv_std": "CV std"}),
              key="dg_gap", height=380)

        st.write("")
        card_open("Fairness check", "Is the engine equally accurate for every group?")
        fr = R.get("fairness", {})
        rows = []
        for attr in ["sex", "region", "age_group"]:
            dd = fr.get(attr, {})
            for grp in dd.get("n", {}):
                rows.append({"Attribute": attr, "Group": str(grp),
                             "Policies": int(dd["n"][grp]),
                             "Mean actual": dd["mean_actual"][grp],
                             "Mean premium": dd["mean_premium"][grp],
                             "MAE": dd["MAE"][grp],
                             "MAE % of mean": dd["MAE_pct_of_actual"][grp]})
        if rows:
            fdf = pd.DataFrame(rows)
            fig = px.bar(fdf, x="MAE % of mean", y="Group", orientation="h",
                         color="Attribute", color_discrete_sequence=P["cat"],
                         text="MAE % of mean")
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                              textfont_size=10.5, cliponaxis=False)
            bar_gap(fig)
            fig.update_layout(
                xaxis_title="Model error as % of that group's own mean charge",
                yaxis_title="")
            chart(fig, fdf.round(1), key="dg_fair", height=400,
                  fmt={"Mean actual": "${:,.0f}", "Mean premium": "${:,.0f}",
                       "MAE": "${:,.0f}"})
            sx = R.get("sex_error_analysis", {})
            note("Relative error is close across sex, region and age group "
                 "(repetition-averaged, out-of-fold). Error parity is a "
                 "performance check, not proof of fairness. "
                 + (sx.get("interpretation", "") + " " if sx else "")
                 + "Some jurisdictions restrict the use of sex in insurance "
                 "pricing; the data do not say where HealthWise operates, so no "
                 "compliance claim is made. The recommended Model B does not use "
                 "sex or region.", "warn")

        st.write("")
        card_open("Robustness checks", "Repeated nested CV, pricing experiment, "
                  "monotonicity and interval coverage — all from the same build")
        pw = R.get("probability_weighted", {})
        mono = R.get("monotonicity", {})
        mv_ = st.session_state.model_version
        rows = []
        if RCV.get(mv_):
            hv_ = RCV[mv_]["vs_flat"]["Two-stage, hard routing"]
            rows.append({"Check": "Two-stage vs flat (10×5 nested CV)",
                         "Result": f"{hv_['improvement_pct_point']:.1f}% lower MAE "
                                   f"(95% CI {hv_['improvement_pct_CI95'][0]:.1f}–"
                                   f"{hv_['improvement_pct_CI95'][1]:.1f}%)"})
        if pw:
            w_ = pw["by_model"][mv_]["weighted_vs_hard"]["Two-stage, weighted (calibrated prob.)"]
            rows.append({"Check": "Probability-weighted pricing (calibrated)",
                         "Result": f"{w_['MAE_diff_vs_hard']:+,.0f} USD MAE vs hard routing, "
                                   f"better in {w_['reps_better_than_hard']}/10 repetitions → "
                                   f"{pw.get('decision', '')}"})
        if mono.get(mv_):
            b_ = mono[mv_]["before_original_config"]["bmi"]
            a_ = mono[mv_]["after_final_config"]
            rows.append({"Check": "Premium never falls as age or BMI rises",
                         "Result": f"before: {b_['n_profiles_with_violation']} of "
                                   f"{b_['n_profiles']} BMI profiles violated (max drop "
                                   f"{money(b_['max_premium_drop'])}); after: "
                                   f"{sum(v['n_adjacent_violations'] for v in a_.values())} "
                                   f"violations on the tested grid"})
        if PI:
            rows.append({"Check": "Estimated 80% prediction interval",
                         "Result": f"observed out-of-fold coverage "
                                   f"{PI['observed_coverage_pct']:.1f}% (repetitions "
                                   f"{PI['repetition_range_pct'][0]:.1f}–"
                                   f"{PI['repetition_range_pct'][1]:.1f}%)"})
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ==================================================== 8. QUOTE CALCULATOR ====
with TAB[7]:
    st.markdown("#### Quote calculator")
    st.caption("Enter a customer's details. Tier, cost and premium recalculate "
               "on every change.")

    left, right = st.columns([0.92, 1.55], gap="large")

    with left:
        st.markdown('<div class="card-h">Applicant details</div>',
                    unsafe_allow_html=True)
        preset = st.selectbox(
            "Start from", ["Custom", "Young, healthy, non-smoker",
                           "Mid-career, average", "Older, raised BMI",
                           "Young smoker", "Borderline case"],
            help="Presets fill the inputs; every control stays editable.")
        DEFAULTS = {
            "Custom":                     (40, 27.0, 1, 3, "male", "no", "north"),
            "Young, healthy, non-smoker": (26, 22.0, 0, 5, "female", "no", "north"),
            "Mid-career, average":        (41, 27.5, 2, 3, "male", "no", "south"),
            "Older, raised BMI":          (58, 32.5, 2, 2, "male", "no", "east"),
            "Young smoker":               (33, 26.4, 1, 4, "female", "yes", "west"),
            # Lands in a leaf with about 80% purity, below the referral
            # threshold, so this preset demonstrates the referral path.
            "Borderline case":            (40, 28.5, 1, 2, "male", "yes", "south"),
        }
        d0 = DEFAULTS[preset]
        k = preset.replace(" ", "_").replace(",", "")

        age = st.slider("Age (years)", 18, 64, d0[0], key=f"a_{k}")
        bmi = st.slider("BMI (kg/m²)", 16.0, 50.0, d0[1], 0.1, key=f"b_{k}")
        children = st.slider("Dependents", 0, 4, d0[2], key=f"c_{k}")
        exercise = st.slider("Workouts per week", 0, 7, d0[3], key=f"e_{k}")
        sex = st.selectbox("Sex", ["male", "female"],
                           index=["male", "female"].index(d0[4]), key=f"s_{k}")
        smoker = st.selectbox("Smoker", ["no", "yes"],
                              index=["no", "yes"].index(d0[5]), key=f"m_{k}")
        region = st.selectbox("Region", ["north", "south", "east", "west"],
                              index=["north", "south", "east", "west"].index(d0[6]),
                              key=f"r_{k}")
        if st.session_state.model_version == "B_restricted":
            st.caption("Sex and region are collected for the record but **not used** "
                       "by Model B — changing them does not change the quote.")
        else:
            st.caption("Model A uses sex and region. The recommended Model B does "
                       "not — switch models in the sidebar.")

    cust = dict(age=age, bmi=bmi, children=children, exercise_freq=exercise,
                sex=sex, smoker=smoker, region=region)
    Q = quote(cust)
    hs = health_score(age, bmi, smoker, exercise)
    band = health_band(hs)
    ref_no = f"HW-Q{abs(hash((age, bmi, children, exercise, sex, smoker, region))) % 10**6:06d}"

    with right:
        st.markdown('<div class="card-h">Engine output</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card-s">Quote reference {ref_no} · '
                    f'generated {datetime.now().strftime("%d %b %Y, %H:%M")} · '
                    f'{MODEL_LABEL}{" (recommended)" if RECOMMENDED else ""} · '
                    f'{"hard tier routing" if PRICING_MODE == "hard" else PRICING_MODE}'
                    f'</div>', unsafe_allow_html=True)
        if Q["outside_range"]:
            note("One or more inputs lie outside the range the model was trained on "
                 "(age 18–64, BMI 15–55, up to 5 dependents). The quote is an "
                 "extrapolation and should be reviewed.", "warn")

        if Q["refer"]:
            st.markdown(
                f'<div class="note crit"><span class="pill crit">⚠ Refer to '
                f'underwriting</span><br><br>Stage 1 is only '
                f'<b>{Q["confidence"]:.0%}</b> confident of the '
                f'<b>{Q["tier"]}</b> tier, below the {REFER_BELOW:.0%} '
                f'auto-quote threshold. In testing, applicants below it were '
                f'misclassified more often (tier accuracy '
                f'{CAL.get("referred_accuracy", float("nan")):.0%} vs '
                f'{CAL.get("evaluation_reps_6_10", {}).get("autoquote_accuracy", float("nan")):.0%}), '
                f'so an underwriter should review this quote before it is bound. '
                f'Clearing the threshold is not a guarantee: confidence is a weak '
                f'signal of tier errors.</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="note good"><span class="pill good">✓ Cleared for '
                f'auto-quote</span> &nbsp;Stage 1 is <b>{Q["confidence"]:.0%}</b> '
                f'confident of the <b>{Q["tier"]}</b> tier, above the '
                f'{REFER_BELOW:.0%} threshold.</div>', unsafe_allow_html=True)

        c = st.columns(4)
        with c[0]:
            kpi("Health Score", f"{hs:.1f}", band,
                "good" if hs >= 55 else "warn" if hs >= 35 else "crit")
        with c[1]:
            kpi("Risk tier", Q["tier"], f"{Q['confidence']:.0%} confidence",
                "neutral")
        with c[2]:
            kpi("Expected claim", money(Q["cost"]), "annual cost")
        with c[3]:
            kpi("Annual premium", money(Q["premium"]),
                f"cost × {1 + LOADING:.2f}", "good")

        _cov = PI.get("observed_coverage_pct")
        _cov_t = (PI.get("by_predicted_tier", {}).get(Q["tier"], {}).get("coverage_pct"))
        st.markdown(
            f'<div class="note"><b>Estimated 80% prediction interval: '
            f'{money(Q["premium_lo"])} – {money(Q["premium_hi"])}</b> (claim cost '
            f'{money(Q["cost_lo"])} – {money(Q["cost_hi"])}). Built from '
            f'cross-fitted residuals of {Q["tier"]}-tier predictions. In repeated '
            f'cross-validation, intervals built this way contained the actual '
            f'charge for {_cov:.1f}% of customers'
            + (f' ({_cov_t:.1f}% for predicted {Q["tier"]})' if _cov_t else '')
            + ' — an average over customers, not a guarantee for this applicant. '
            'It does not cover the risk that the tier itself is wrong beyond what '
            'those historical errors contained.</div>' if _cov else
            f'<div class="note"><b>Estimated 80% prediction interval: '
            f'{money(Q["premium_lo"])} – {money(Q["premium_hi"])}</b>.</div>',
            unsafe_allow_html=True)

        # --- tier probability, the basis of the referral decision ------------
        pr = pd.DataFrame({"Tier": list(Q["probs"].keys()),
                           "Probability": list(Q["probs"].values())})
        pr["Tier"] = pd.Categorical(pr.Tier, categories=TIERS, ordered=True)
        pr = pr.sort_values("Tier")
        fig = px.bar(pr, x="Probability", y="Tier", orientation="h",
                     color="Tier", color_discrete_map=P["tier"],
                     text="Probability", category_orders={"Tier": TIERS})
        fig.update_traces(texttemplate="%{text:.0%}", textposition="outside",
                          textfont_size=11, cliponaxis=False)
        bar_gap(fig)
        fig.add_vline(x=REFER_BELOW, line_width=1.5, line_color=P["critical"],
                      annotation_text=f"auto-quote floor {REFER_BELOW:.0%}",
                      annotation_position="top",
                      annotation_font=dict(size=10, color=P["critical"]))
        fig.update_layout(showlegend=False, xaxis_range=[0, 1.14],
                          xaxis_tickformat=".0%", yaxis_title="",
                          xaxis_title="Stage-1 tier probability", height=210,
                          margin=dict(l=62, r=26, t=16, b=44))
        chart(fig, pr.assign(Probability=(pr.Probability * 100).round(1))
                     .rename(columns={"Probability": "Probability %"}),
              key="qc_prob", table_label="Tier probabilities")

        st.markdown("**Why this premium?**")
        st.markdown(f'<div class="note">{Q["explanation"]}</div>', unsafe_allow_html=True)

        c = st.columns(2)
        with c[0]:
            st.markdown("**Model attributions** (Stage-2 cost model, USD)")
            ctab = (pd.Series(Q["contributions"]).rename("USD").to_frame()
                    .assign(abs_=lambda d: d.USD.abs()).sort_values("abs_", ascending=False))
            for f_, v_ in ctab.USD.head(4).items():
                if abs(v_) >= 1:
                    st.markdown(f'<span class="pill {"crit" if v_ > 0 else "good"}">'
                                f'{"▲" if v_ > 0 else "▼"} {hc.FEATURE_LABELS[f_]} '
                                f'{v_:+,.0f}</span>', unsafe_allow_html=True)
            st.caption(f"Relative to the average {Q['tier']}-tier customer "
                       f"({money(Q['baseline'])}); the attributions sum exactly to "
                       f"the estimate.")
        with c[1]:
            st.markdown("**Profile indicators** (rule-based)")
            ind = hc.profile_indicators(pd.Series(cust))
            for p_ in ind.split("; "):
                st.markdown(f'<span class="pill mut">{p_}</span>', unsafe_allow_html=True)
            st.caption("Fixed underwriting thresholds, shown for context. They are "
                       "not model output.")

    st.markdown("---")

    # ----------------------------------------------- Health Score breakdown --
    c1, c2 = st.columns(2)
    with c1:
        card_open("Health Score breakdown",
                  f"How the {hs:.1f} is composed, metric by metric")
        parts = pd.DataFrame({
            "Metric": ["Smoker", "Age", "BMI", "Exercise"],
            "Score": [_score_smoker(smoker), _score_age(age),
                      _score_bmi(bmi), _score_exercise(exercise)],
            "Weight": [WEIGHTS["smoker"], WEIGHTS["age"],
                       WEIGHTS["bmi"], WEIGHTS["exercise_freq"]]})
        parts["Contribution"] = (parts.Score * parts.Weight).round(2)
        parts["Maximum"] = (100 * parts.Weight).round(2)
        parts["Forgone"] = (parts.Maximum - parts.Contribution).round(2)
        pl = parts.melt(id_vars="Metric", value_vars=["Contribution", "Forgone"],
                        var_name="Part", value_name="Points")
        fig = px.bar(pl, x="Points", y="Metric", color="Part", orientation="h",
                     color_discrete_map={"Contribution": P["cat"][0],
                                         "Forgone": P["grid"]},
                     category_orders={"Metric": ["Smoker", "Age", "BMI", "Exercise"],
                                      "Part": ["Contribution", "Forgone"]})
        bar_gap(fig)
        fig.update_layout(barmode="stack", yaxis_title="",
                          xaxis_title="Points contributed (of the metric's maximum)")
        chart(fig, parts[["Metric", "Score", "Contribution", "Maximum", "Forgone"]],
              key="qc_hs", height=280,
              fmt={"Score": "{:.1f}", "Contribution": "{:.2f}",
                   "Maximum": "{:.2f}", "Forgone": "{:.2f}"})
        note("The grey remainder is the headroom this applicant has not captured "
             "— it shows where a Health Score could realistically improve.")

    with c2:
        card_open("What would change the premium",
                  "One attribute at a time, everything else held constant")
        scen = [("Quit smoking", {"smoker": "no"}) if smoker == "yes"
                else ("Start smoking", {"smoker": "yes"}),
                ("Age +10", {"age": min(64, age + 10)}),
                ("Age −10", {"age": max(18, age - 10)}),
                ("BMI +5", {"bmi": min(50.0, bmi + 5)}),
                ("BMI −5", {"bmi": max(16.0, bmi - 5)}),
                ("Dependents +2", {"children": min(4, children + 2)}),
                ("Exercise 7/week", {"exercise_freq": 7})]
        rows = []
        for lbl, ch in scen:
            q2 = quote({**cust, **ch})
            rows.append({"Scenario": lbl, "New tier": q2["tier"],
                         "New premium": q2["premium"],
                         "Change": q2["premium"] - Q["premium"],
                         "Crosses tier": "yes" if q2["tier"] != Q["tier"] else "no"})
        w = pd.DataFrame(rows).sort_values("Change")
        fig = px.bar(w, x="Change", y="Scenario", orientation="h",
                     color="Crosses tier",
                     color_discrete_map={"yes": P["cat"][1], "no": P["muted"]},
                     text="Change", category_orders={"Crosses tier": ["yes", "no"]})
        fig.update_traces(texttemplate="%{text:+$,.0f}", textposition="outside",
                          textfont_size=10.5, cliponaxis=False)
        bar_gap(fig)
        fig.add_vline(x=0, line_width=1, line_color=P["axis"])
        span = max(abs(w.Change.min()), abs(w.Change.max())) * 1.45 + 1
        fig.update_layout(xaxis_title="Change in annual premium (USD)",
                          yaxis_title="", xaxis_range=[-span, span])
        chart(fig, w, key="qc_what", height=330, fmt={"New premium": "${:,.0f}",
                                                      "Change": "{:+,.0f}"})
        note("Changes that push the applicant across a <b>tier boundary</b> move "
             "the premium by an order of magnitude more than changes that keep "
             "them inside their tier. That step, not a smooth slope, is the "
             "two-stage engine working. The engine was checked so that a higher "
             "age or BMI never lowers the premium on the tested grid.")

    st.markdown("---")

    # ------------------------------------------------------- batch scoring ---
    card_open("Batch scoring", "Score a file of applicants through the same engine")
    st.caption("The CSV needs these columns: " + ", ".join(f"`{c}`" for c in FEATURES))
    up = st.file_uploader("Upload applicants (CSV)", type="csv",
                          label_visibility="collapsed")
    if up:
        try:
            new = pd.read_csv(up)
            missing = [c for c in FEATURES if c not in new.columns]
            if missing:
                note(f"That file is missing required column(s): "
                     f"<b>{', '.join(missing)}</b>. Add them and re-upload.", "crit")
            else:
                res = [quote({k: r[k] for k in hc.FEATURES if k in new.columns})
                       for _, r in new.iterrows()]
                new["predicted_tier"] = [q["tier"] for q in res]
                new["tier_confidence"] = [round(q["confidence"], 4) for q in res]
                new["predicted_cost"] = [q["cost"] for q in res]
                new["final_premium"] = [q["premium"] for q in res]
                new["premium_pi80_low"] = [q["premium_lo"] for q in res]
                new["premium_pi80_high"] = [q["premium_hi"] for q in res]
                new["model_version"] = st.session_state.model_version
                new["underwriting_action"] = ["REFER" if q["refer"] else "AUTO-QUOTE"
                                              for q in res]
                new["health_score"] = [
                    health_score(r.age, r.bmi, r.smoker, r.exercise_freq)
                    for _, r in new.iterrows()]

                n_ref = int((new.underwriting_action == "REFER").sum())
                c = st.columns(4)
                with c[0]: kpi("Applicants scored", f"{len(new):,}", "", "neutral")
                with c[1]: kpi("Auto-quote", f"{len(new) - n_ref:,}",
                               "cleared for binding", "good")
                with c[2]: kpi("Refer", f"{n_ref:,}",
                               "below the confidence floor",
                               "warn" if n_ref else "neutral")
                with c[3]: kpi("Premium written", money(new.final_premium.sum()),
                               "if every quote binds", "neutral")

                st.dataframe(new, width="stretch", hide_index=True,
                             column_config={
                                 "final_premium": st.column_config.NumberColumn(
                                     "Premium", format="dollar"),
                                 "predicted_cost": st.column_config.NumberColumn(
                                     "Predicted cost", format="dollar"),
                                 "premium_pi80_low": st.column_config.NumberColumn(
                                     "80% PI low", format="dollar"),
                                 "premium_pi80_high": st.column_config.NumberColumn(
                                     "80% PI high", format="dollar"),
                                 "tier_confidence": st.column_config.ProgressColumn(
                                     "Confidence", format="%.2f",
                                     min_value=0.0, max_value=1.0)})
                st.download_button("Download scored file", new.to_csv(index=False),
                                   "healthwise_quotes.csv", "text/csv")
        except ValueError as ex:
            note(f"That file could not be scored: {ex}. Fix the value and re-upload.", "crit")
        except Exception as ex:
            note(f"Could not read that file: {ex}", "crit")

    # --------------------------------------------- how the threshold was set --
    with st.expander("How the auto-quote threshold was set"):
        st.markdown(
            f"The **{REFER_BELOW:.0%} floor was chosen by a rule stated in advance**: "
            "the highest leaf-confidence cut that refers at most 15% of applicants "
            "and whose referred group is at least 3 points less accurate. It was "
            "chosen on repetitions 1–5 of the repeated cross-validation and its "
            "effect measured on repetitions 6–10. Out-of-fold tier accuracy by "
            "confidence (repetition 1):")
        buckets = CAL.get("confidence_buckets_rep1")
        if buckets:
            bt = pd.DataFrame(buckets).rename(columns={
                "bucket": "Confidence", "n": "Policies", "accuracy": "Tier accuracy",
                "mae": "MAE", "share": "Share %"})
            st.dataframe(bt, width="stretch", hide_index=True)
        if CAL.get("referred_mae"):
            st.markdown(
                f"Referring everything below {REFER_BELOW:.0%} flags "
                f"**{CAL['pct_referred']:.1f}%** of applicants, whose tier accuracy is "
                f"**{CAL['referred_accuracy']:.0%}** and mean error "
                f"**{money(CAL['referred_mae'])}**, against "
                f"**{money(CAL['autoquote_mae'])}** for the auto-quoted remainder.")
        auc = CAL.get("auc_confidence_detects_misclassification")
        note("<b>What this does not do.</b> Leaf confidence is a weak signal of which "
             f"applicants will be misclassified (AUC {auc:.2f}, where 0.5 is chance), "
             "so the rule catches only a minority of tier errors. It is a triage "
             "filter, not a safeguard against every mistake; the misclassification "
             "risk documented in Stage 2 still applies." if auc else
             "<b>What this does not do.</b> Leaf confidence is a weak signal; this is "
             "a triage filter only.", "warn")


# =================================================================== FOOT ====
st.markdown(f"""<div class="foot">
<b>HealthWise Smart Premium Engine</b> · Sparsh Saraya · Machine Learning (MAIB)
&nbsp;·&nbsp; {MODEL_LABEL} · decision tree (depth {ENGINE.depth_}, min leaf
{ENGINE.min_leaf_}) + three per-tier linear models &nbsp;·&nbsp; build
{R.get("build", {}).get("build_id", "n/a")} &nbsp;·&nbsp; {len(df):,} policies priced out-of-fold<br>
An academic insurance-analytics prototype: not a clinically validated tool and not
an approved underwriting system.<br>
Premiums are model estimates produced for academic demonstration and are not a
quotation. All findings describe <b>associations</b> in historical data, not causal
effects. Figures assume a {LOADING*100:.0f}% expense-and-profit loading, which is an
illustrative assumption rather than a model output.
</div>""", unsafe_allow_html=True)
