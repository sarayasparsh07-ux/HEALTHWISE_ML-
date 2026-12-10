"""
Build the two-page Executive Brief and the one-page Model Card.

Reads only results/results.json, models/model_metadata.json and
data/healthwise_enriched.csv (all written by run_pipeline.py), so both
documents carry the same build ID and numbers as the full report. Writes DOCX
to reports/; convert to PDF with LibreOffice:
    soffice --headless --convert-to pdf --outdir reports reports/HealthWise_Executive_Brief.docx
    soffice --headless --convert-to pdf --outdir reports reports/HealthWise_Model_Card.docx
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402

with open("results/results.json") as fh:
    R = json.load(fh)
with open("models/model_metadata.json") as fh:
    META = json.load(fh)
F = pd.read_csv("data/healthwise_enriched.csv")
os.makedirs("reports", exist_ok=True)

NAVY = RGBColor(0x1B, 0x49, 0x65)
GREY = RGBColor(0x5A, 0x6A, 0x78)
BUILD = R["build"]["build_id"]
RC = R["repeated_cv"]["final"]
REC = R["model_A_vs_B"]["recommendation"]["recommended_model"]
LABEL_A = "Model A — Full Analytical Model"
LABEL_B = "Model B — Restricted Model"
REC_LABEL = LABEL_B if REC == "B_restricted" else LABEL_A
HA = RC["A_analytical"]["vs_flat"]["Two-stage, hard routing"]
HB = RC["B_restricted"]["vs_flat"]["Two-stage, hard routing"]
HR = RC[REC]["vs_flat"]["Two-stage, hard routing"]
BM = RC[REC]["by_method"]
CL = RC[REC]["classification"]
PW = R["probability_weighted"]
WV = PW["by_model"][REC]["weighted_vs_hard"]["Two-stage, weighted (calibrated prob.)"]
DET = PW["by_model"][REC]["detail"]["hard"]
MONO = R["monotonicity"]
PI = R["prediction_interval"]
SEX = R["sex_error_analysis"][REC]
CC = R["confidence_calibration"]
TEA = R["tier_error_anatomy"]
OD = R["oof_discrepancy"]
ABc = R["model_A_vs_B"]["comparison"]
SM = R["smoker_table"]
H = R["hypothesis"]
DEPLOY_URL = None   # no verified deployment exists; never fill this in unverified


def money(v):
    return f"${v:,.0f}"


def ci(v, dp=1):
    return f"{v[0]:.{dp}f}–{v[1]:.{dp}f}%"


def shade(cell, hexcolor):
    el = OxmlElement("w:shd")
    el.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(el)


def new_doc(margins=0.55, base=9.0):
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Inches(8.27), Inches(11.69)   # A4
    s.top_margin = s.bottom_margin = Inches(margins)
    s.left_margin = s.right_margin = Inches(margins)
    st = d.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(base)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(2)
    st.paragraph_format.line_spacing = 1.0
    return d


def P(d, text="", size=9.0, bold=False, italic=False, color=None, after=2,
      align=None, runs=None):
    p = d.add_paragraph()
    for t, b in (runs or [(text, bold)]):
        r = p.add_run(t)
        r.font.size = Pt(size)
        r.bold = b
        r.italic = italic
        if color:
            r.font.color.rgb = color
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(0)
    if align:
        p.alignment = align
    return p


def H2(d, text, size=10.5, before=4):
    p = P(d, text, size, True, color=NAVY, after=1.5)
    p.paragraph_format.space_before = Pt(before)
    return p


def B(d, text, size=9.2, lead=None):
    p = d.add_paragraph(style="List Bullet")
    if lead:
        r = p.add_run(lead)
        r.bold = True
        r.font.size = Pt(size)
    r = p.add_run(text)
    r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.0
    return p


def T(d, headers, rows, widths, size=8.0, right=(), header_fill="1B4965", zebra=True):
    t = d.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(255, 255, 255)
        shade(c, header_fill)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            r = p.add_run(str(v))
            r.font.size = Pt(size)
            if i in right:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if zebra and ri % 2 == 1:
                shade(cells[i], "EEF4F8")
    t.autofit = False
    for i, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[i] * 1440)))
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
            for p in row.cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(0)
    return t


def kpi_row(d, items):
    t = d.add_table(rows=2, cols=len(items))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    w = 7.1 / len(items)
    for i, (big, small) in enumerate(items):
        for r_, (txt, sz, bold, col) in enumerate(((big, 15, True, NAVY), (small, 7.6, False, GREY))):
            c = t.rows[r_].cells[i]
            c.text = ""
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(txt)
            run.font.size = Pt(sz)
            run.bold = bold
            run.font.color.rgb = col
            shade(c, "EAF4FA")
            c.width = Inches(w)
    return t


# ============================================================ BRIEF ==========
fig, ax = plt.subplots(figsize=(7.2, 1.55), dpi=200)
labels = ["Flat model (today)", "Two-stage engine", "Weighted pricing (tested, rejected)"]
keys = ["Flat regression", "Two-stage, hard routing", "Two-stage, weighted (calibrated prob.)"]
vals = [BM[k]["MAE"]["mean"] for k in keys]
lo = [BM[k]["MAE"]["mean"] - BM[k]["MAE"]["min"] for k in keys]
hi = [BM[k]["MAE"]["max"] - BM[k]["MAE"]["mean"] for k in keys]
cols = ["#9AA5B1", "#2A78D6", "#C9A227"]
ax.barh(labels[::-1], vals[::-1], xerr=[lo[::-1], hi[::-1]], color=cols[::-1],
        height=.6, capsize=3, ecolor="#333")
for y, v in enumerate(vals[::-1]):
    ax.text(v + 120, y, f"${v:,.0f}", va="center", fontsize=8)
ax.set_xlabel("Mean absolute pricing error per policy (USD), 10 × 5 repeated nested CV; "
              "whiskers = range over 10 repetitions", fontsize=7)
ax.tick_params(labelsize=7.5)
ax.set_xlim(0, max(vals) * 1.18)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
fig.tight_layout()
fig.savefig("figures/29_brief_headline.png", dpi=200)
plt.close(fig)

d = new_doc()
# --- title band
t = d.add_table(rows=1, cols=1)
c = t.rows[0].cells[0]
shade(c, "1B4965")
c.text = ""
p = c.paragraphs[0]
r = p.add_run("HealthWise Smart Premium Engine — Executive Brief")
r.bold = True
r.font.size = Pt(15)
r.font.color.rgb = RGBColor(255, 255, 255)
p2 = c.add_paragraph()
r = p2.add_run(f"Sparsh Saraya · Machine Learning (MAIB), SP Jain School of Global Management · "
               f"10 December 2026 · results build {BUILD}")
r.font.size = Pt(8)
r.font.color.rgb = RGBColor(0xDD, 0xE8, 0xF0)
P(d, "", after=1)

H2(d, "Objective and problem", before=0)
P(d, "HealthWise prices every health policy with one flat formula, overcharging low-risk "
     "customers (who leave) and undercharging high-risk ones (who stay at a loss). The "
     "project tests a two-stage alternative: classify each applicant into a risk tier "
     "(Low / Medium / High), then estimate their annual claim cost with a model built for "
     "that tier, and load it by 23% (15% expenses + 8% profit, an assumption) to get a "
     "premium.", 9.4)
H2(d, "Data and method")
P(d, f"1,203 records × 17 columns (course dataset, provenance undocumented); 3 duplicates "
     f"removed, 36 missing values median-imputed → 1,200 customers. Five irrelevant columns "
     f"dropped after statistical testing. Stage 1: a depth-{META['models']['healthwise_model_restricted.joblib']['stage1'].split('max_depth=')[1].split(',')[0]} "
     f"decision tree; Stage 2: one linear regression per tier. Evaluated by 10 × 5 repeated "
     f"nested cross-validation (50 outer folds): all tuning, calibration and interval "
     f"fitting happen inside each fold's training data, and Stage 1 predicts the tier "
     f"Stage 2 uses. Uncertainty from a customer-level bootstrap.", 9.4)

H2(d, f"Headline result — recommended {REC_LABEL}")
kpi_row(d, [(f"{HR['improvement_pct_point']:.0f}%", f"lower pricing error\n95% CI {ci(HR['improvement_pct_CI95'], 0)}"),
            (money(HR["MAE_mean"]), f"average error per policy\n(flat model: {money(HR['flat_MAE_mean'])})"),
            (f"{BM['Two-stage, hard routing']['R2']['mean']:.2f}", f"R² (flat: {BM['Flat regression']['R2']['mean']:.2f})"),
            (f"{CL['accuracy']['mean']:.0%}", "risk tier predicted\ncorrectly"),
            (f"{PI['observed_coverage_pct']:.0f}%", "of actual costs inside\nthe 80% interval")])
P(d, "", after=1)
d.add_picture("figures/29_brief_headline.png", width=Inches(7.1))
d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
P(d, f"Figures for the recommended {REC_LABEL} (no sex or region): "
     f"{HR['improvement_pct_point']:.1f}% (95% CI {ci(HR['improvement_pct_CI95'])}); the ten "
     f"repetitions range from {HR['rep_improvement_pct']['min']:.1f}% to "
     f"{HR['rep_improvement_pct']['max']:.1f}%. Comparison — {LABEL_A} (adds sex and region): "
     f"{HA['improvement_pct_point']:.1f}% (95% CI {ci(HA['improvement_pct_CI95'])}), MAE "
     f"{money(HA['MAE_mean'])}, marginally more accurate.", 7.8, italic=True, color=GREY, after=3)

H2(d, "What the evaluation found")
B(d, f" The earlier single-split result ($6,167 → $1,535, 75.1%) was a favourable draw: only "
     f"{OD['share_of_folds_at_or_below_single_split']*100:.0f}% of 50 test folds did as well, "
     f"because it held fewer tier mistakes than usual. The repeated-CV figure is the headline.",
  lead="Robust, but smaller than first reported.")
B(d, f" Blending the three tier models by the classifier's probabilities raised average "
     f"error by {money(WV['MAE_diff_vs_hard'])} and lost in {10 - WV['reps_better_than_hard']} "
     f"of 10 repetitions; hard tier routing is kept.",
  lead="Probability-weighted pricing tested and rejected.")
mb = MONO["A_analytical"]["before_original_config"]["bmi"]
B(d, f" Initially {mb['pct_profiles_with_violation']:.0f}% of tested BMI profiles (Model A grid) saw the "
     f"premium fall (by up to {money(mb['max_premium_drop'])}) when BMI rose, from a tree "
     f"leaf fitted to five customers. Tuning the leaf size removed every violation on the "
     f"tested grid and improved accuracy.",
  lead="A pricing inconsistency found and fixed.")
B(d, f" Each quote's estimated 80% interval contained the actual cost for "
     f"{PI['observed_coverage_pct']:.1f}% of customers out-of-fold, holding in every tier, "
     f"for both sexes and for smokers and non-smokers.",
  lead="Uncertainty is quantified and checked.")
B(d, f" Smokers cost {H['ratio']:.1f}× as much as non-smokers ({money(H['mean_smoker'])} vs "
     f"{money(H['mean_nonsmoker'])}); age and BMI follow. Region, zodiac sign and four other "
     f"fields carry no signal.",
  lead="Cost drivers.")
B(d, f" When the tier is right, the average error is {money(DET['MAE_correctly_classified'])}; "
     f"when it is wrong ({1 - CL['accuracy']['mean']:.0%} of customers), "
     f"{money(DET['MAE_misclassified'])}. Tree confidence identifies these cases only weakly "
     f"(AUC {CC['auc_confidence_detects_misclassification']:.2f}).",
  lead="The governing risk is tier misclassification.")

d.add_page_break()

# --- page 2
H2(d, f"Recommendation: {REC_LABEL}, as a supervised pilot", before=0)
P(d, f"{LABEL_A} is marginally more accurate: removing sex and region raises average error "
     f"by {ABc['MAE_pct_change_B_vs_A']:+.2f}% "
     f"(95% CI {ABc['MAE_pct_change_CI95'][0]:+.2f}% to {ABc['MAE_pct_change_CI95'][1]:+.2f}%), "
     f"which is within noise. Model B is preferred because it drops two inputs whose use in pricing some "
     f"jurisdictions restrict (for example the EU since the Test-Achats ruling, Case "
     f"C-236/09). The data do not say where HealthWise operates, so no compliance claim is "
     f"made. Hard tier routing is kept; the engine should run alongside current pricing, "
     f"with underwriters reviewing quotes, before any automated use.", 9.4)
T(d, ["Why this model", "Evidence (10 × 5 repeated nested CV)"], [
    ("Accuracy", f"MAE {money(HR['MAE_mean'])}, R² {BM['Two-stage, hard routing']['R2']['mean']:.3f}; "
                 f"tier accuracy {CL['accuracy']['mean']:.1%}, macro F1 {CL['f1_macro']['mean']:.3f}"),
    ("Versus Model A", f"Model A MAE {money(HA['MAE_mean'])} ({HA['improvement_pct_point']:.1f}%); "
                       f"Model B {ABc['MAE_pct_change_B_vs_A']:+.2f}% (CI includes zero); identical "
                       f"tier assignment and subgroup results — not fairer, just fewer inputs"),
    ("Consistent pricing", "No premium decrease as age or BMI rises on the tested grid"),
    ("Honest uncertainty", f"80% interval coverage {PI['observed_coverage_pct']:.1f}% "
                           f"(repetitions {PI['repetition_range_pct'][0]:.1f}–{PI['repetition_range_pct'][1]:.1f}%)"),
    ("Explainable", "Every quote states its tier rule and the dollar attribution of each "
                    "input; 0 of 1,200 explanations contradict the predicted tier"),
], [1.4, 5.7], 8.6)

H2(d, "Fairness")
sb = SEX["by_sex"]
P(d, f"Relative pricing error is equal for women and men "
     f"({sb['female']['MAE_pct_of_actual']:.1f}% vs {sb['male']['MAE_pct_of_actual']:.1f}% of "
     f"actual cost). Women's tier-misclassification rate is about one point higher "
     f"({sb['female']['error_rate_pct']:.1f}% vs {sb['male']['error_rate_pct']:.1f}%) in all "
     f"10 repetitions, but the difference is not statistically significant at customer level "
     f"(p = {SEX['fisher_p_stable']:.2f}; adjusted p = {SEX['adjusted_logit_male_p']:.2f}) and "
     f"is the same in Model B, which never sees sex. It should be monitored. Error parity is "
     f"a performance check, not proof of fairness.", 9.4)
H2(d, "Smokers versus non-smokers")
P(d, f"{int(SM['n']['yes'])} smokers (30%) against {int(SM['n']['no'])} non-smokers. Mean "
     f"estimated premium {money(SM['mean_premium']['yes'])} vs {money(SM['mean_premium']['no'])}; "
     f"mean Health Score {SM['mean_health']['yes']:.0f} vs {SM['mean_health']['no']:.0f}. "
     f"Pricing error {money(SM['mean_abs_err_repeated_cv']['yes'])} vs "
     f"{money(SM['mean_abs_err_repeated_cv']['no'])} (smokers' costs are higher, so their "
     f"dollar errors are larger); interval coverage {SM['interval_coverage_pct']['yes']:.0f}% vs "
     f"{SM['interval_coverage_pct']['no']:.0f}%. These are associations, not causal effects.", 9.4)

H2(d, "Limitations")
B(d, " 1,200 records of undocumented provenance (possibly synthetic); only 268 High-tier "
     "customers; no medical history, occupation or income.", lead="Data.")
B(d, f" About 7% of customers get the wrong tier and are mispriced by roughly "
     f"{DET['MAE_misclassified']/DET['MAE_correctly_classified']:.0f}× the normal error. They are "
     f"almost always the same {TEA['n_persistent']} customers, whose recorded tier and cost do "
     f"not match their inputs; random forests, gradient boosting and a dedicated error "
     f"detector cannot identify them either, so this is a data gap (e.g. medical history), "
     f"not a tuning problem. Monotonicity is verified on a grid, not proven.", lead="Model.")
B(d, " The 23% loading is assumed. The Health Score is descriptive, its weights learned "
     "from cost, and it is not clinically validated. Stored age is a year-difference age.",
  lead="Pricing and scoring.")
H2(d, "Monitoring and human oversight")
B(d, " realised versus predicted cost by tier (MAE, RMSE); tier accuracy overall, by sex "
     "and by smoker status; 80% interval coverage; input drift in age, BMI and smoking mix; "
     "monotonicity on every retrain; unusual premium changes.", lead="Track monthly:")
B(d, " MAE more than 15% above the validated level, coverage outside 75–85%, or a widening "
     "sex or smoker gap triggers recalibration or retraining.", lead="Act when:")
B(d, " every quote is reviewed by an underwriter during the pilot; any production use "
     "needs independent actuarial, legal and regulatory review.", lead="Human oversight:")
H2(d, "Status")
P(d, ("Dashboard: deployment-ready; Streamlit Community Cloud deployment pending (no account "
      "access from the build environment), so no public link is given. "
      if not DEPLOY_URL else f"Dashboard: {DEPLOY_URL} (verified). ")
     + "Full report (HealthWise_Final_Report) and one-page model card accompany this brief; "
       "24 automated tests pass.", 9.4)
P(d, "An academic insurance-analytics prototype — not a clinically validated tool, not a "
     "commercially approved underwriting system, and its premiums are illustrative estimates, "
     "not quotations.", 8.2, italic=True, color=GREY, after=0)
d.save("reports/HealthWise_Executive_Brief.docx")
print("saved reports/HealthWise_Executive_Brief.docx")

# ======================================================== MODEL CARD =========
mc = new_doc(margins=0.5, base=8.6)
t = mc.add_table(rows=1, cols=1)
c = t.rows[0].cells[0]
shade(c, "1B4965")
c.text = ""
p = c.paragraphs[0]
r = p.add_run("Model Card — HealthWise Two-Stage Premium Engine")
r.bold = True
r.font.size = Pt(14)
r.font.color.rgb = RGBColor(255, 255, 255)
r = p.add_run(f"     build {BUILD} · structure after Mitchell et al. (2019)")
r.font.size = Pt(7.5)
r.font.color.rgb = RGBColor(0xDD, 0xE8, 0xF0)
P(mc, "", after=0)

m = META["models"]["healthwise_model_restricted.joblib" if REC == "B_restricted" else "healthwise_model.joblib"]
rows = [
    ("1. Identification",
     f"Project: HealthWise Smart Premium Engine. Recommended academic pricing prototype: "
     f"{REC_LABEL} (no sex or region); alternative analytical model: {LABEL_A} (adds sex "
     f"and region). Results build {BUILD} ({R['build']['timestamp_utc'][:10]}); card revised "
     f"2026-12-10. Type: two-stage — {m['stage1']} classifies the "
     f"risk tier; one LinearRegression per tier estimates annual claim cost; premium = cost × "
     f"1.23. Status: academic prototype (coursework), not in production. Developer: Sparsh "
     f"Saraya (student). No organisation owns or has approved this model."),
    ("2. Intended use",
     "Academic demonstration of health-risk segmentation and illustrative insurance-cost "
     "estimation; teaching and assessment of a supervised two-stage modelling workflow."),
    ("3. Out of scope",
     "Clinical diagnosis or medical advice; solely automated underwriting; real commercial "
     "quotation; unsupervised decisions about any individual's eligibility, cover or price; "
     "any population other than the one in the training data."),
    ("4. Data",
     "healthwise.csv, a course-supplied dataset of undocumented provenance (it may be "
     "synthetic). 1,203 × 17 → 1,200 after removing 3 duplicates; 36 values median-imputed. "
     f"Inputs: {', '.join(m['features'])}. Targets: risk_tier (Stage 1), annual_charge "
     "(Stage 2). Dropped: 5 irrelevant fields, weight_kg and date_of_birth (redundant). "
     "Limitations: small High tier (268), no medical history, age stored as a "
     "year-difference age, target construction undocumented."),
    ("5. Architecture",
     f"Depth and minimum leaf size chosen by inner CV, gated by a monotonicity check; "
     f"categorical encoders fixed to the valid domain; hard routing on the predicted tier. "
     f"Probability-weighted pricing (Platt-calibrated) was tested and rejected. Estimated "
     f"80% interval: tier-conditional conformal offsets from cross-fitted residuals. "
     f"Premium = cost × (1 + 0.15 + 0.08), an assumed loading."),
    ("6. Performance",
     f"10 × 5 repeated nested CV, {REC_LABEL}: MAE {money(BM['Two-stage, hard routing']['MAE']['mean'])} "
     f"(reps {money(BM['Two-stage, hard routing']['MAE']['min'])}–{money(BM['Two-stage, hard routing']['MAE']['max'])}), "
     f"RMSE {money(BM['Two-stage, hard routing']['RMSE']['mean'])}, R² "
     f"{BM['Two-stage, hard routing']['R2']['mean']:.3f}; flat model MAE {money(HR['flat_MAE_mean'])}. "
     f"Improvement {HR['improvement_pct_point']:.1f}% (95% bootstrap CI {ci(HR['improvement_pct_CI95'])}). "
     f"Tier accuracy {CL['accuracy']['mean']:.3f}, balanced {CL['balanced_accuracy']['mean']:.3f}, "
     f"macro F1 {CL['f1_macro']['mean']:.3f}, ROC-AUC {CL['roc_auc_ovr_macro']['mean']:.3f}. 80% "
     f"interval coverage {PI['observed_coverage_pct']:.1f}%. Misclassified customers' MAE "
     f"{money(DET['MAE_misclassified'])} vs {money(DET['MAE_correctly_classified'])}. "
     f"{LABEL_A}: MAE {money(HA['MAE_mean'])}, {HA['improvement_pct_point']:.1f}% (CI "
     f"{ci(HA['improvement_pct_CI95'])}) — marginally more accurate."),
    ("7. Fairness",
     f"B vs A: MAE {ABc['MAE_pct_change_B_vs_A']:+.2f}% (CI "
     f"{ABc['MAE_pct_change_CI95'][0]:+.2f} to {ABc['MAE_pct_change_CI95'][1]:+.2f}); B "
     f"recommended for its narrower inputs, not for demonstrated fairness. Tier misclassification women {sb['female']['error_rate_pct']:.1f}% vs men "
     f"{sb['male']['error_rate_pct']:.1f}% (not significant, p = {SEX['fisher_p_stable']:.2f}; "
     f"same in Model B); relative error equal ({sb['female']['MAE_pct_of_actual']:.1f}% vs "
     f"{sb['male']['MAE_pct_of_actual']:.1f}%). Smokers: coverage "
     f"{SM['interval_coverage_pct']['yes']:.0f}% vs {SM['interval_coverage_pct']['no']:.0f}%, "
     f"tier misclassification {SM['tier_misclassification_pct']['yes']:.1f}% vs "
     f"{SM['tier_misclassification_pct']['no']:.1f}%. Subgroups (e.g. 72 underweight) are "
     f"small; parity is not proof of fairness; age and smoking may act as proxies."),
    ("8. Limitations",
     "Unrepresentative or synthetic sample possible; 1,200 rows; historical costs embed past "
     "access and pricing; risk_tier construction unknown; Health Score weights learned from "
     "cost and not clinically validated; leaf confidence detects errors weakly (AUC "
     f"{CC['auc_confidence_detects_misclassification']:.2f}) and {TEA['pct_persistent']:.1f}% of "
     "customers are misclassified in almost every repetition by every classifier tested "
     "(not identifiable from the inputs); monotonicity verified on a grid "
     "only; bootstrap CI approximate; no evidence of generalisation to other populations, "
     "periods or markets."),
    ("9. Monitoring",
     "Monthly: input drift (age, BMI, smoking mix, PSI); prediction drift (tier mix, mean "
     "premium); realised MAE/RMSE by tier; tier accuracy; 80% interval coverage; tier "
     "accuracy and relative error by sex and by smoker status; monotonicity on every "
     "retrain; quote changes > 25% for unchanged inputs. Recalibrate or retrain if MAE "
     "rises > 15% above the validated level, coverage leaves 75–85%, a subgroup gap widens "
     "by > 2 points, any monotonicity violation appears, or the input mix shifts materially."),
    ("10. Human oversight",
     "Every quote reviewed by an underwriter in any pilot; referral of low-confidence quotes "
     f"(< {CC['threshold']:.0%}) is triage only. Any practical pricing or underwriting use "
     "requires independent actuarial, legal and regulatory review. No approval authority "
     "has reviewed this model."),
]
T(mc, ["Section", "Details"], rows, [1.15, 6.12], 8.7)
P(mc, "Academic prototype. Premiums are illustrative estimates, not quotations. Full "
      "evidence: HealthWise_Final_Report; results/validation_report.md.", 7.8,
  italic=True, color=GREY, after=0)
mc.save("reports/HealthWise_Model_Card.docx")
print("saved reports/HealthWise_Model_Card.docx")
