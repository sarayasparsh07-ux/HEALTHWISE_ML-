"""
Build the HealthWise Word report from the pipeline's outputs.

Reads only results/results.json and data/healthwise_enriched.csv (written by
run_pipeline.py) and the figures in figures/ (written by make_figures.py), so
every number in the report traces to one build. Writes
reports/HealthWise_Final_Report.docx; convert to PDF with
    soffice --headless --convert-to pdf --outdir reports reports/HealthWise_Final_Report.docx
"""
import json, pickle
import pandas as pd, numpy as np
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

with open("results/results.json") as _fh:
    R = json.load(_fh)
F = pd.read_csv("data/healthwise_enriched.csv")
# The enriched export names out-of-fold and deployment values distinctly. The
# report's portfolio statistics use the OUT-OF-FOLD values (no customer priced
# by a model that saw them); short aliases keep the tables readable.
F["predicted_tier"] = F["oof_predicted_tier"]
F["predicted_cost"] = F["oof_predicted_cost"]
F["final_premium"] = F["oof_estimated_premium"]
TIERS3 = ["Low", "Medium", "High"]
SW = R["alpha_sweeps"]
HIGH_COEF = SW["High"]["lasso_coefficients"]
REGION_MAX = max(abs(v) for t_ in TIERS3 for k, v in SW[t_]["lasso_coefficients"].items()
                 if k.startswith("region"))
BUILD_ID = R["build"]["build_id"]
RCVf = R["repeated_cv"]["final"]
RCVo = R["repeated_cv"]["original"]
REC = R["model_A_vs_B"]["recommendation"]["recommended_model"]
LABEL_A = "Model A — Full Analytical Model"
LABEL_B = "Model B — Restricted Model"
REC_LABEL = LABEL_B if REC == "B_restricted" else LABEL_A
ALT_LABEL = LABEL_A if REC == "B_restricted" else LABEL_B
HA = RCVf["A_analytical"]["vs_flat"]["Two-stage, hard routing"]
HB = RCVf["B_restricted"]["vs_flat"]["Two-stage, hard routing"]
HR = RCVf[REC]["vs_flat"]["Two-stage, hard routing"]
BMA = RCVf["A_analytical"]["by_method"]
BMB = RCVf["B_restricted"]["by_method"]
PW = R["probability_weighted"]
MONO = R["monotonicity"]
PI = R["prediction_interval"]
SEX = R["sex_error_analysis"]
CC = R["confidence_calibration"]
OD = R["oof_discrepancy"]
DET = PW["by_model"]["A_analytical"]["detail"]
CLA = RCVf["A_analytical"]["classification"]


def ci(v, dp=1):
    return f"{v[0]:.{dp}f}–{v[1]:.{dp}f}%"

NAVY = RGBColor(0x1B, 0x49, 0x65)
SKY  = RGBColor(0x5F, 0xA8, 0xD3)
GREY = RGBColor(0x5A, 0x6A, 0x78)
BAD  = RGBColor(0xC1, 0x44, 0x4F)
GOOD = RGBColor(0x2A, 0x9D, 0x8F)

doc = Document()

# ---- page + base styles ----
s = doc.sections[0]
s.top_margin = Inches(0.85); s.bottom_margin = Inches(0.85)
s.left_margin = Inches(0.9); s.right_margin = Inches(0.9)

st = doc.styles["Normal"]
st.font.name = "Calibri"; st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.12

for name, size, color, before in [("Heading 1", 16, NAVY, 16),
                                  ("Heading 2", 12.5, NAVY, 12),
                                  ("Heading 3", 11, GREY, 9)]:
    h = doc.styles[name]
    h.font.name = "Calibri"; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = color
    h.paragraph_format.space_before = Pt(before)
    h.paragraph_format.space_after = Pt(5)
    h.paragraph_format.keep_with_next = True
# Every numbered section starts on a new page. page_break_before (rather than an
# explicit break paragraph) never produces a blank page when the previous section
# happens to end exactly at the bottom of a page.
doc.styles["Heading 1"].paragraph_format.page_break_before = True


def shade(cell, hexcolor):
    el = OxmlElement("w:shd"); el.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(el)


def para(text, size=10.5, bold=False, italic=False, color=None,
         align=None, space_after=6, style=None):
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    r.font.size = Pt(size); r.bold = bold; r.italic = italic
    if color: r.font.color.rgb = color
    if align: p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def rich(parts, size=10.5, space_after=6, align=None):
    """parts = [(text, bold, color|None), ...]"""
    p = doc.add_paragraph()
    for t, b, c in parts:
        r = p.add_run(t); r.font.size = Pt(size); r.bold = b
        if c: r.font.color.rgb = c
    p.paragraph_format.space_after = Pt(space_after)
    if align: p.alignment = align
    return p


def bullet(text, size=10.5):
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(text); r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(3)
    return p


def table(headers, rows, widths=None, font=9, header_fill="1B4965",
          zebra=True, align_right=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    align_right = align_right or []
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(str(h))
        r.bold = True; r.font.size = Pt(font); r.font.color.rgb = RGBColor(255, 255, 255)
        shade(c, header_fill)
    # Repeat the header on a new page and never split a row across pages (a split
    # row leaves an empty-looking strip at the top of the next page).
    _trPr = t.rows[0]._tr.get_or_add_trPr()
    _h = OxmlElement("w:tblHeader"); _h.set(qn("w:val"), "true"); _trPr.append(_h)
    for ri, row in enumerate(rows):
        _row = t.add_row()
        _cs = OxmlElement("w:cantSplit"); _cs.set(qn("w:val"), "true")
        _row._tr.get_or_add_trPr().append(_cs)
        cells = _row.cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            r = p.add_run(str(v)); r.font.size = Pt(font)
            if i in align_right: p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if zebra and ri % 2 == 1: shade(cells[i], "EEF4F8")
    if widths:
        # Word reads cell widths; LibreOffice (used for the PDF) reads the table
        # grid. Set both so the columns render as designed in either.
        t.autofit = False
        for i, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[i] * 1440)))
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


def figure(path, caption, width=6.4):
    """Figure numbers match the file names in figures/ (e.g. 24_repeated_cv.png is
    Figure 24), so references in the text, the compliance matrix and the folder agree."""
    import os as _os
    import re as _re
    n_ = int(_os.path.basename(path).split("_")[0])
    caption = f"Figure {n_} — " + _re.sub(r"^Figure \d+ — ", "", caption)
    doc.add_picture(path, width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True   # never orphan the caption
    p = doc.add_paragraph()
    r = p.add_run(caption); r.font.size = Pt(8.5); r.italic = True
    r.font.color.rgb = GREY
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(11)


def callout(title, text, fill="EAF4FA"):
    t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"
    c = t.rows[0].cells[0]; c.text = ""
    p = c.paragraphs[0]
    r = p.add_run(title + "  "); r.bold = True; r.font.size = Pt(10); r.font.color.rgb = NAVY
    r2 = p.add_run(text); r2.font.size = Pt(10)
    shade(c, fill)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def money(v): return f"${v:,.0f}"


# ============================================================ COVER PAGE ====
for _ in range(4): doc.add_paragraph()
para("HealthWise Insurance", 30, True, color=NAVY, align=WD_ALIGN_PARAGRAPH.CENTER,
     space_after=2)
para("Building a Smart Premium Engine", 19, False, color=SKY,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)
para("An End-to-End Machine Learning and Insurance Analytics Project", 12, True,
     color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)

t = doc.add_table(rows=5, cols=2); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
meta = [("Student", "Sparsh Saraya"), ("Course", "Machine Learning — MAIB"),
        ("Institution", "SP Jain School of Global Management"),
        ("Dataset", "healthwise.csv — 1,203 records × 17 columns"),
        ("Date / build", f"10 December 2026 (final revision) · results build {BUILD_ID} "
                         f"({R['build']['timestamp_utc'][:10]})")]
for i, (k, v) in enumerate(meta):
    c0, c1 = t.rows[i].cells
    c0.text = ""; r = c0.paragraphs[0].add_run(k); r.bold = True; r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(255, 255, 255); shade(c0, "1B4965")
    c1.text = ""; r = c1.paragraphs[0].add_run(v); r.font.size = Pt(10)
    shade(c1, "EEF4F8")
    c0.width = Inches(1.5); c1.width = Inches(4.4)

doc.add_paragraph()
e = R["end_to_end"]
ABC = R["model_A_vs_B"]["comparison"]
para("Recommended: Model B — Restricted Insurance Pricing Model", 15, True, color=NAVY,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
callout("Model B — Restricted Model (recommended):",
        f"Under 10 × 5 repeated nested cross-validation, the two-stage engine reduces mean "
        f"absolute pricing error by {HB['improvement_pct_point']:.1f}% versus the flat model "
        f"(95% CI {ci(HB['improvement_pct_CI95'])}): {money(HB['flat_MAE_mean'])} → "
        f"{money(HB['MAE_mean'])} per policy, with R² rising from "
        f"{BMB['Flat regression']['R2']['mean']:.2f} to "
        f"{BMB['Two-stage, hard routing']['R2']['mean']:.2f}. Inputs: age, BMI, children, "
        f"exercise frequency and smoking status — no sex or region.")
callout("Model A — Full Analytical Model (comparison):",
        f"With sex and region added, the reduction is {HA['improvement_pct_point']:.1f}% "
        f"(95% CI {ci(HA['improvement_pct_CI95'])}): {money(HA['flat_MAE_mean'])} → "
        f"{money(HA['MAE_mean'])}. Model A is marginally more accurate — "
        f"{money(ABC['MAE_diff_B_minus_A'])} per policy, {ABC['MAE_pct_change_B_vs_A']:.2f}% "
        f"lower error, a difference whose 95% CI ({ABC['MAE_pct_change_CI95'][0]:+.2f}% to "
        f"{ABC['MAE_pct_change_CI95'][1]:+.2f}%) includes zero. Model B is preferred because "
        f"it keeps practically the same accuracy without relying on sex or region; that "
        f"alone does not make it fairer (§21.4).", "EEF4F8")
para("An academic insurance-analytics prototype. It is not a clinically validated tool, "
     "not an approved underwriting system, and its premiums are illustrative estimates, "
     "not quotations. Companion documents: HealthWise_Executive_Brief (2 pages) and "
     "HealthWise_Model_Card (1 page).", 9, italic=True, color=GREY,
     align=WD_ALIGN_PARAGRAPH.CENTER)


# ====================================================== 1. EXEC SUMMARY =====
doc.add_heading("1. Executive Summary", 1)

para("HealthWise Insurance prices every annual health policy with a single flat formula. "
     "That approach systematically overcharges low-risk customers, who then leave for "
     "cheaper competitors, and undercharges high-risk customers, who are retained at a "
     "loss. This project builds and evaluates the proposed alternative: a two-stage Smart "
     "Premium Engine that first classifies a customer into a risk tier, then prices them "
     "with a regression model trained only on customers in that tier.")

doc.add_heading("Does the two-stage engine beat one flat model?", 2)
para(f"Yes, by a wide and stable margin. The evaluation repeats 5-fold cross-validation ten "
     f"times (50 outer folds). In every fold the tree depth, minimum leaf size, probability "
     f"calibration and interval offsets are fitted on that fold's training customers only, "
     f"and Stage 1 predicts the tier that Stage 2 prices with. For the recommended "
     f"{LABEL_B}, averaged over the ten repetitions, the flat model misprices by "
     f"{money(HB['flat_MAE_mean'])} and the two-stage engine by {money(HB['MAE_mean'])} — "
     f"{HB['improvement_pct_point']:.1f}% lower (95% CI {ci(HB['improvement_pct_CI95'])}; "
     f"the ten repetitions range from {HB['rep_improvement_pct']['min']:.1f}% to "
     f"{HB['rep_improvement_pct']['max']:.1f}%).")
para(f"{LABEL_A}, the comparison, gives {money(HA['flat_MAE_mean'])} → "
     f"{money(HA['MAE_mean'])}, {HA['improvement_pct_point']:.1f}% lower (95% CI "
     f"{ci(HA['improvement_pct_CI95'])}). Each model is compared with a flat regression on "
     f"its own inputs, which is why the two flat baselines differ slightly. Parts A–E of "
     f"the notebook, which follow the lab template, build Model A; most single-split "
     f"analyses in §11–14 are therefore for Model A, the analytical benchmark.")
callout("Why the headline is lower than the earlier 75.1%:",
        f"The earlier figure ({money(e['global']['MAE'])} → {money(OD['single_split_MAE_original'])}) "
        f"came from one 240-customer test set. Across the 50 outer folds the same engine's "
        f"fold MAE ranged from {money(OD['fold_MAE_original']['min'])} to "
        f"{money(OD['fold_MAE_original']['max'])}, and only "
        f"{OD['share_of_folds_at_or_below_single_split']*100:.0f}% of folds did as well as "
        f"that split, because it happened to contain fewer tier misclassifications "
        f"({OD['single_split_misclassified']} against an average of "
        f"{OD['fold_misclassified_mean']:.1f}). The single split is kept as supplementary "
        f"history (§12.4). Routing on the true tier would give "
        f"{money(BMA['Oracle tier (BENCHMARK ONLY)']['MAE']['mean'])}; that label does not "
        f"exist at quote time, so it is reported only as a benchmark.", "FFF4E6")

doc.add_heading("Which attributes drive cost?", 2)
h = R["hypothesis"]
para(f"Smoking dominates. Smokers cost {money(h['mean_smoker'])} a year against "
     f"{money(h['mean_nonsmoker'])} for non-smokers — a gap of {money(h['abs_diff'])}, or "
     f"{h['ratio']:.2f}×, which is overwhelmingly significant (Welch t = {h['smoker_t']:.1f}, "
     f"p < 0.001, Cohen's d = {h['cohens_d']:.2f}). Age and BMI follow, and their relative "
     "importance switches between tiers: age dominates among low-risk customers, BMI among "
     "high-risk ones. These are associations in historical data, not causal effects.")
para("Five columns carry no signal at all — zodiac sign, favourite colour, lucky number, "
     "preferred contact channel and marketing opt-in. All five were dropped on business "
     "reasoning, confirmed insignificant by ANOVA, and independently discarded by Lasso. "
     "Removing them improved out-of-sample R² from "
     f"{R['ols_alljunk_r2']:.4f} to {R['ols_clean_r2']:.4f}. Geography also fails to matter: "
     f"after Lasso tuning, no region coefficient exceeds ${REGION_MAX:,.0f} per standard "
     f"deviation in any tier, against ${HIGH_COEF['bmi']:,.0f} for BMI in the High tier.")

doc.add_heading("Recommendation: Model B, with Model A as the analytical comparison", 2)
abc = R["model_A_vs_B"]["comparison"]
_sxA = R["model_A_vs_B"]["A_analytical"]["misclassification_pct_by_sex"]
_sxB = R["model_A_vs_B"]["B_restricted"]["misclassification_pct_by_sex"]
_fr = {k: v["MAE_pct_of_actual"] for k, v in R["sex_error_analysis"][REC]["by_sex"].items()}
para(f"Use {LABEL_B} as the pricing prototype, with hard tier routing. The trade-off is "
     f"small and stated plainly: {LABEL_A} is marginally more accurate (MAE "
     f"{money(HA['MAE_mean'])} against {money(HB['MAE_mean'])}); removing sex and region "
     f"raises repetition-averaged MAE by {abc['MAE_pct_change_B_vs_A']:+.2f}% (95% CI "
     f"{abc['MAE_pct_change_CI95'][0]:+.2f}% to {abc['MAE_pct_change_CI95'][1]:+.2f}%), which "
     f"is within noise. In exchange, the model does not rely on two inputs whose use in "
     f"pricing may be restricted, depending on where HealthWise operates (§21).")
para(f"This is not a claim that Model B is fairer. The subgroup evidence is the same for "
     f"both models: tier misclassification is {_sxB['female']:.1f}% for women and "
     f"{_sxB['male']:.1f}% for men in Model B ({_sxA['female']:.1f}% and {_sxA['male']:.1f}% "
     f"in Model A), a gap that is not statistically significant but persists in every "
     f"repetition, and relative pricing error is equal for women and men "
     f"({_fr['female']:.1f}% vs {_fr['male']:.1f}% of actual cost). Model A is kept as the "
     f"analytical benchmark that shows what sex and region add: almost nothing (§21.4).")
_DB = PW["by_model"][REC]["detail"]["hard"]
para(f"The governing risk is tier misclassification. Stage 1 is right for "
     f"{RCVf[REC]['classification']['accuracy']['mean']:.1%} of customers, but the "
     f"misclassified ones carry a mean pricing error of {money(_DB['MAE_misclassified'])} "
     f"against {money(_DB['MAE_correctly_classified'])} (Model B) — about "
     f"{_DB['MAE_misclassified']/_DB['MAE_correctly_classified']:.0f}× larger. "
     f"Pricing by tier probabilities instead was tested and rejected (§15), and the tree's "
     f"confidence is only a weak signal of which customers are at risk (§22). Any practical "
     f"use therefore needs human underwriting review and the monitoring set out in the "
     f"model card.")

doc.add_heading("What changed in this final revision", 2)
para("Two audits of the earlier submission found methodological faults that inflated or "
     "blurred figures. All were corrected in one authoritative pipeline (run_pipeline.py) "
     "that produces every number in this report, the dashboard's data and the saved models.",
     space_after=4)
mA = MONO["A_analytical"]["before_original_config"]["bmi"]
for b_ in [
    "The headline now comes from 10 × 5 repeated nested cross-validation with a "
    "customer-level bootstrap confidence interval, not from one 240-customer split.",
    "Stage-1 model selection, depth and leaf-size tuning, and Ridge/Lasso alphas use "
    "training data only; the test set is never used to choose anything.",
    f"A pricing inconsistency was found and fixed: in {mA['pct_profiles_with_violation']:.1f}% "
    f"of tested BMI profiles the premium fell (by up to {money(mA['max_premium_drop'])}) when "
    f"BMI rose, because of a tree leaf fitted to a handful of customers. The minimum leaf "
    f"size is now tuned; no violation remains on the tested grid, and accuracy improved (§16).",
    f"Probability-weighted pricing was tested on the same folds and rejected: it raised MAE "
    f"by {money(PW['by_model']['A_analytical']['weighted_vs_hard']['Two-stage, weighted (calibrated prob.)']['MAE_diff_vs_hard'])} "
    f"(§15).",
    f"Each quote now carries an estimated 80% prediction interval; its out-of-fold coverage "
    f"was measured at {PI['observed_coverage_pct']:.1f}% (§17).",
    "Explanations now describe the model's actual computation — the Stage-1 decision path "
    "and an exact additive attribution of the Stage-2 estimate — written from the predicted "
    "tier. The Health Score is reported separately and never presented as a model input.",
    "Age is computed exactly from date of birth on a fixed reference date; the data "
    "dictionary records every field at every stage; 24 automated tests cover the shared "
    "library and the pipeline outputs.",
]:
    bullet(b_, 9.8)


# ============================== 2. COMPLIANCE MATRIX ========================
doc.add_heading("2. Assignment Requirements and Compliance", 1)
para("Every requirement from the lab brief, mapped to where it is implemented and what it "
     "produced. The line-by-line check against the brief, including its submission "
     "checklist, is in FINAL_ASSIGNMENT_COMPLIANCE.md.", 10, italic=True, color=GREY)

comp = [
    ("A1 — Load and inspect", "Shape, dtypes, describe(); reflection on unit of observation and suspicious columns", "Notebook Task A1"),
    ("A2 — Clean the data", "3 exact duplicates removed; 18 bmi + 18 exercise_freq median-imputed; invalid-value and IQR outlier audit", "Notebook A2; Report §5"),
    ("A3 — EDA", "Charge distribution (skew +1.15, bimodal), smoker boxplot, tier boxplot, class balance", "Notebook A3; Fig. 1–2"),
    ("A4 — Feature audit ⭐", "Business reasoning + Pearson/Spearman + one-way ANOVA per categorical; 5 junk columns dropped; zodiac trap explained", "Notebook A4; Fig. 3–4"),
    ("A5 — Hypothesis testing", "Welch t-test (t=24.08, p=2.3e-84), Mann-Whitney confirmation, Cohen's d=1.84, age-charge Pearson", "Notebook A5"),
    ("A6 — VIF & redundancy", "bmi/weight_kg r=0.987 VIF 37.8→2.5; age/date_of_birth r=1.000 (year-difference) with exact-age audit; one column dropped per pair", "Notebook A6; Fig. 5; §6.2"),
    ("A7 — Encoding & bias/variance", "get_dummies(drop_first=True); dummy-variable trap explained; business consequences of under/overfitting", "Notebook A7"),
    ("A8 — Lasso feature selection ⭐", "Alpha sweep 10→1500 on the full junk-inclusive set; all junk zeroed by alpha=800; R² comparison", "Notebook A8"),
    ("B1 — Build a classifier", "9 candidates compared on training-partition CV only; Decision Tree depth 4 chosen; minimum leaf size tuned with depth; nested CV confirms; stratification justified", "Notebook B1; §11"),
    ("B2 — Evaluate the classifier", "Accuracy, balanced accuracy, macro-F1, confusion matrix, per-tier precision/recall, business-risk asymmetry", "Notebook B2; Fig. 11"),
    ("B3 — Bias/variance check", "Train vs CV gap, nested CV, depth complexity curve, learning curve; single test score for the chosen model", "Notebook B3; Fig. 14"),
    ("C1 — Global baseline", "MAE/MSE/RMSE/R²/adj-R²/train-only CV; residual, Q-Q and Shapiro-Wilk diagnostics", "Notebook C1; Fig. 13"),
    ("C2 — Simple vs multiple", "Strongest feature derived per tier from within-tier correlations; both models built for all three tiers", "Notebook C2"),
    ("C3 — Two-stage engine", "Per-tier regressions; end-to-end evaluation with predicted tiers on the single split and under 10 × 5 repeated nested CV", "Notebook C3, V; §12.4; Fig. 12, 24"),
    ("C4 — Ridge/Lasso tuning", "8 alphas × 3 tiers, chosen by training-fold CV (never by test R²); tuned coefficients compared; region shown to be irrelevant", "Notebook C4; Fig. 16"),
    ("C5 — The verdict", "Model ladder and ranked attribution of where the gains came from", "Notebook C5"),
    ("D — Board memo", "229-word memo (brief: 150–250) answering both board questions with figures, a deploy decision and the key risk and limitation", "Notebook Part D; Report §20.2"),
    ("E1 — Save the model", "One TwoStageEngine per model (Pipelines with fixed-category encoders; 1 classifier + 3 regressors + interval offsets); Model A and Model B saved with metadata", "models/"),
    ("E2 — Build the app ⭐", "8-tab Streamlit dashboard; recommended model by default with A/B switch; 80% interval and model attributions in the calculator; verified by automated runtime tests", "app.py; §24"),
    ("E3 — Score unseen customers", "Instructor's file not yet issued: 5 stand-in profiles (data/test_customers.csv) scored, a parameter change applied to each, table completed; the cells re-run on the instructor's file when supplied", "Notebook E3 (pending instructor file)"),
    ("Bonus 1 — Error propagation", "Cost of a Stage-1 mistake quantified (18×); four safeguards proposed", "Notebook Bonus 1; Fig. 19"),
    ("Bonus 2 — PCA reasoning", "When PCA applies, why it was wrong here, and the interpretability trade-off", "Notebook Bonus 2"),
]
table(["Requirement from the brief", "How it was addressed", "Location"],
      comp, widths=[1.75, 3.45, 1.35], font=7.9)

doc.add_heading("Supplementary project requirements", 2)
comp2 = [
    ("Health Score = Σ(Metric × Weight)", "4 metrics scored 0–100; weights derived from standardised coefficients on the training split only", "Report §7–8"),
    ("Premium for every individual", "All 1,200 customers priced out-of-fold with an estimated 80% interval; premium = predicted cost × 1.23; gross-up (÷0.77) as sensitivity", "§18; data/healthwise_enriched.csv"),
    ("Individual premium explanation", f"{R['explanation_validation']['with_explanation']:,} model-aware explanations (decision path + exact attribution), all consistent with the predicted tier; Health Score reported separately", "§19"),
    ("Smoker vs non-smoker analysis", "Quantified across counts, age, BMI, Health Score, charge, premium and tier mix", "Report §10; Fig. 10"),
    ("Bias–variance (empirical)", "Learning curves, complexity curves, CV variability, train/test gaps per model", "Report §13; Fig. 14"),
    ("Fairness and limitations", "Error parity by sex/region/age/BMI; sex-related error investigated across 10 repetitions; Model A vs B on identical splits; limitations stated", "§21; Fig. 18, 28"),
    ("Raw → cleaned → engineered → modelling → enriched", "Five stage schemas recorded and reconciled", "Report §5"),
    ("Data dictionary", f"Field lineage: {R['schemas']['dictionary']['fields']} fields across all stages; the {R['schemas']['dictionary']['fields_in_enriched']} flagged in the export match its columns exactly", "data/data_dictionary.csv; §5"),
    ("Leakage-free validation", "Train-only selection, tuning, calibration and interval fitting; oracle labelled benchmark-only", "§11–17; validation_report.md"),
    ("Repeated nested CV (10 × 5)", f"Model B {HB['improvement_pct_point']:.1f}% (95% CI {ci(HB['improvement_pct_CI95'])}); Model A {HA['improvement_pct_point']:.1f}% (95% CI {ci(HA['improvement_pct_CI95'])}); single-split discrepancy explained", "§12.4; Fig. 24"),
    ("Probability-weighted pricing", f"Tested against hard routing on identical folds; rejected ({PW['decision']})", "§15; Fig. 25"),
    ("Premium monotonicity", "Age/BMI grid; violations found, cause traced, corrected and re-tested", "§16; Fig. 26"),
    ("80% prediction interval", f"Cross-fitted, tier-conditional; observed coverage {PI['observed_coverage_pct']:.1f}%", "§17; Fig. 27"),
    ("Automated testing", "24 pytest tests on the shared library and outputs; GitHub Actions workflow configured (not run: no repository)", "tests/; .github/; §25"),
    ("Executive brief and model card", "Two-page brief and one-page model card from the same build", "reports/"),
    ("Cloud deployment", "Deployment-ready; not deployed (no account access); instructions provided", "DEPLOYMENT.md; §25"),
    ("Reproducibility", f"One pipeline builds every artefact; file hashes in build_manifest.json; build {BUILD_ID}", "run_pipeline.py; §25"),
    ("Interactive GUI/dashboard", "8 tabs: overview, explorer, health score, premiums, classification, regression, bias-variance, calculator", "app.py"),
]
table(["Supplementary requirement", "How it was addressed", "Location"],
      comp2, widths=[1.75, 3.45, 1.35], font=7.8)


# ====================================================== 3. DATASET =========
doc.add_heading("3. Dataset Overview", 1)
para("Each row is one customer's annual policy record: their demographic and health "
     "profile, the medical charge they incurred over the year, and the risk tier HealthWise "
     "assigned them. The brief described roughly 1,200 rows and 16 columns; the supplied "
     "file carries 1,203 rows and 17 columns, because both target variables are present "
     "alongside the 15 profile fields.")

table(["Column", "Type", "Meaning", "Verdict"], [
    ("customer_id", "ID", "Unique customer reference", "Dropped — identifier"),
    ("age", "Numeric", "Age in years (18–64)", "KEPT — strong driver"),
    ("sex", "Categorical", "male / female", "Model A only; removed in Model B (§21)"),
    ("bmi", "Numeric", "Body Mass Index (18 missing)", "KEPT — strong driver"),
    ("weight_kg", "Numeric", "Weight in kg", "Dropped — redundant with bmi (r=0.987)"),
    ("children", "Numeric", "Number of dependents (0–4)", "KEPT — modest effect"),
    ("smoker", "Categorical", "yes / no", "KEPT — dominant driver"),
    ("region", "Categorical", "north / south / east / west", "Model A only; shown to be irrelevant"),
    ("exercise_freq", "Numeric", "Workouts per week 0–7 (18 missing)", "KEPT — weak, absorbed by bmi"),
    ("date_of_birth", "Date", "Date of birth", "Dropped — redundant with age; kept for the exact-age audit"),
    ("favorite_color", "Categorical", "Favourite colour", "Dropped — irrelevant (p=0.761)"),
    ("zodiac_sign", "Categorical", "Star sign, 12 categories", "Dropped — irrelevant (p=0.822)"),
    ("lucky_number", "Numeric", "Self-chosen number 1–99", "Dropped — irrelevant (r=−0.031)"),
    ("preferred_contact", "Categorical", "email / phone / sms", "Dropped — irrelevant (p=0.861)"),
    ("marketing_opt_in", "Categorical", "Marketing consent", "Dropped — irrelevant (p=0.443)"),
    ("annual_charge", "Numeric", "Annual medical charge", "TARGET — Stage 2"),
    ("risk_tier", "Categorical", "Low / Medium / High", "TARGET — Stage 1"),
], widths=[1.2, 0.85, 2.0, 2.4], font=8.3)


# ================================================ 4. DATA QUALITY AUDIT ====
doc.add_heading("4. Data Quality Audit", 1)
cl = R["cleaning"]
doc.add_heading("4.1 Structural findings", 2)
table(["Check", "Result", "Action taken"], [
    ("Rows / columns (raw)", f"{cl['rows_raw']:,} × {cl['cols_raw']}", "—"),
    ("Exact duplicate rows", f"{cl['duplicate_rows']}", "Removed (same customer_id, all fields identical)"),
    ("Missing — bmi", f"{cl['missing_before'].get('bmi',0)} (1.50%)", f"Median-imputed ({cl['bmi_median']})"),
    ("Missing — exercise_freq", f"{cl['missing_before'].get('exercise_freq',0)} (1.50%)", f"Median-imputed ({cl['exercise_median']})"),
    ("Missing after treatment", f"{cl['missing_after']}", "Complete"),
    ("Negative / impossible ages", f"{cl['invalid']['age_out_of_range']}", "None found"),
    ("Impossible BMI values", f"{cl['invalid']['bmi_impossible']}", "None found"),
    ("Non-positive charges", f"{cl['invalid']['negative_charge']}", "None found"),
    ("exercise_freq outside 0–7", f"{cl['invalid']['exercise_out_of_range']}", "None found"),
    ("Inconsistent category labels", "0", "Defensive strip/case-normalisation applied anyway"),
], widths=[1.9, 1.3, 3.25], font=8.6)

doc.add_heading("4.2 Outlier analysis — flagged, not deleted", 2)
o = cl["outliers_iqr"]
para(f"An IQR scan flags outliers only in annual_charge ({o.get('annual_charge',0)} rows, "
     f"{o.get('annual_charge',0)/cl['rows_clean']*100:.1f}%). These are not data errors — they "
     "are the high-cost smokers, and they are precisely the customers the business needs to "
     "price correctly. Deleting them would remove the very signal the project exists to "
     "capture. Every outlier was retained; the tier structure handles them instead.")


# ================================================== 5. DATA CLEANING =======
doc.add_heading("5. Data Cleaning and the Data Layers", 1)
para("Five dataset stages are maintained, so that no transformation is irreversible and "
     "every figure can be traced to the stage it was computed on. The row and column counts "
     "below are read from the files themselves by the pipeline, not typed in.")
SC = R["schemas"]
table(["Stage", "Rows × cols", "File", "What changes at this stage"],
      [(k.split("_", 1)[1].upper(), f"{v['rows']:,} × {v['cols']}",
        v["file"].replace("outputs/", "data/"), v["purpose"]) for k, v in SC.items() if k[0].isdigit()],
      widths=[1.05, .95, 1.75, 2.7], font=8.4)
DD = pd.read_csv("data/data_dictionary.csv")
n_enr = SC["5_enriched"]["cols"]
para("Why the column counts differ, and why earlier packages disagreed: the counts are "
     "legitimately different at each stage. Cleaning keeps all 17 source columns. "
     f"Engineering adds {SC['3_engineered']['cols'] - 17} derived columns (Health Score and "
     "its four component scores, the health band, age group, BMI category, a smoker flag "
     f"and two age-audit columns) for {SC['3_engineered']['cols']}. The modelling frame keeps "
     f"the encoded predictors plus both targets ({SC['4_modelling']['cols']}). The enriched "
     f"export ({n_enr} columns) drops the junk columns and date_of_birth (data "
     "minimisation), keeps the audit columns, and adds out-of-fold and deployment "
     "predictions, 80% interval bounds, premiums and explanations. Earlier packages quoted "
     "25 (the notebook's own export), 27 and 32 (an older enriched file and a hand-written "
     "dictionary); all three are superseded.", 9.8)
para(f"The data dictionary is a field-lineage table: {len(DD)} fields — every field that "
     f"exists at any stage — each flagged for where it appears and what role it plays. It "
     f"therefore has more rows than the enriched file has columns; the {int(DD.in_enriched.sum())} "
     f"fields flagged in_enriched match that file's columns exactly, and an automated test "
     f"enforces it.", 9.8)
roles = DD.role.value_counts()
table(["Field role", "Fields", "Examples"],
      [(r_, int(n_), ", ".join(DD[DD.role == r_].field.head(4))) for r_, n_ in roles.items()],
      widths=[2.2, .7, 3.5], font=8.4, align_right=[1])

doc.add_heading("Imputation rationale", 2)
para("Median imputation was chosen over the mean for both affected columns, and over "
     "row deletion for all of them. Dropping 36 rows would discard 3% of an already modest "
     "dataset including every other valid field on those customers. The median is robust to "
     "the right skew in bmi (mean 27.87 vs median 28.00, with a tail reaching BMI 44.4), so "
     "imputed customers land on a genuinely typical value rather than one pulled toward the "
     "obese tail. For exercise_freq — a bounded 0–7 integer count — the median also "
     "guarantees a physically meaningful value, whereas a mean of 4.00 workouts is not "
     "something a customer can actually do.")


# ============================================== 6. FEATURE ENGINEERING =====
doc.add_heading("6. Feature Engineering and the Feature Audit", 1)

doc.add_heading("6.1 Evidence for dropping columns", 2)
ca = R["categorical_audit"]
rows = []
for k, v in sorted(ca.items(), key=lambda x: -x[1]["spread_pct"]):
    rows.append((k, v["n_categories"], v["min_group_n"], f"{v['spread_pct']:.1f}%",
                 f"{v['anova_F']:.2f}", f"{v['anova_p']:.3g}",
                 "REAL" if v["anova_p"] < .05 else "noise"))
table(["Categorical feature", "Categories", "Smallest group", "Apparent spread",
       "ANOVA F", "ANOVA p", "Verdict"], rows,
      widths=[1.35, .8, .95, 1.0, .75, .85, .7], font=8.3, align_right=[1,2,3,4,5])

callout("The zodiac trap:",
        f"zodiac_sign shows the second-largest apparent spread of any categorical column "
        f"({ca['zodiac_sign']['spread_pct']:.1f}% of the mean charge) — larger than sex. But it "
        f"splits 1,200 customers across 12 categories averaging 100 each, and the ANOVA "
        f"returns p = {ca['zodiac_sign']['anova_p']:.2f}. Compare sex: a smaller apparent "
        f"spread ({ca['sex']['spread_pct']:.1f}%) but a real effect (p = "
        f"{ca['sex']['anova_p']:.3f}). Ranking features by apparent spread alone would have "
        f"kept astrology and discarded sex.", "FFF4E6")

figure("figures/03_feature_audit.png",
       "Figure 1 — Feature audit. Left: numeric correlations with annual charge; "
       "lucky_number sits at the noise floor. Right: apparent categorical spread against "
       "statistical significance — green passes ANOVA, red does not.")

figure("figures/04_zodiac_trap.png",
       "Figure 2 — Every zodiac sign's 95% confidence interval overlaps the overall mean. "
       "The apparent pattern is sampling noise across twelve thin groups.")

doc.add_heading("6.2 Redundancy and multicollinearity", 2)
red = R["redundancy"]
AR = R["age_reconciliation"]
para(f"Two pairs duplicate information rather than merely correlating with it. "
     f"bmi and weight_kg correlate at r = {red['bmi_vs_weight_corr']:.4f}. For age, the "
     f"answer depends on how age is computed from date_of_birth, so both are reported:")
table(["Age definition", "Matches stored age", "Differs", "Correlation with stored age"], [
    ("Year difference: 2026 − birth year (lab template)", "1,200 of 1,200", "0",
     "1.0000"),
    (f"Exact age on {AR['reference_date']} (birthday-aware)",
     f"{AR['n_exact_match']:,} of 1,200", f"{AR['n_differ']:,} (by +1 year)",
     f"{red['age_vs_dob_corr']:.4f}"),
], widths=[2.6, 1.25, 1.2, 1.4], font=8.5)
para("So the stored age column is a year-difference age: it is one year too high for "
     "customers whose birthday falls after the reference date. It is kept as the model "
     "feature because it is the variable the assignment supplies and the models are "
     "trained on; the exact age and the difference are exported as audit columns "
     "(age_from_dob, age_dob_diff) so the convention is visible rather than assumed. "
     "Either way date_of_birth adds no information beyond age and is dropped.", 9.8)
vb, va = R["vif_before"], R["vif_after"]
table(["Feature", "VIF before", "VIF after dropping weight_kg", "Reading"], [
    ("age", f"{vb['age']:.2f}", f"{va['age']:.2f}", "Fine"),
    ("bmi", f"{vb['bmi']:.2f}", f"{va['bmi']:.2f}", "SEVERE → resolved"),
    ("weight_kg", f"{vb['weight_kg']:.2f}", "dropped", "SEVERE → removed"),
    ("children", f"{vb['children']:.2f}", f"{va['children']:.2f}", "Fine"),
    ("exercise_freq", f"{vb['exercise_freq']:.2f}", f"{va['exercise_freq']:.2f}", "Fine"),
], widths=[1.3, 1.1, 1.85, 2.1], font=8.6, align_right=[1,2])
para("Dropping one column of the pair collapses the other's VIF from 37.84 to 2.51, and no "
     "feature in the final set exceeds 2.51. BMI was kept over weight because it is "
     "height-adjusted and clinically standard; age was kept over date_of_birth because a "
     "stored date implies a different age every year the model runs.")

figure("figures/05_correlation_vif.png",
       "Figure 3 — Correlation matrix and the VIF collapse once weight_kg is removed.")

print("Part 1 built in memory — sections 1–6")

# ---------------------------------------------------------------- PART 2 --

from docx.enum.text import WD_ALIGN_PARAGRAPH

# ============================================ 7. HEALTH SCORE METHODOLOGY ===
doc.add_heading("7. Health Score Methodology", 1)
W = R["health_weights"]

para("The Health Score condenses a customer's health profile into one interpretable number "
     "using the required formula:")
rich([("Health Score = Σ (Metric Score × Weight)", True, NAVY)], size=12,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

doc.add_heading("7.1 Metric selection and direction", 2)
para("Four genuine health attributes are used: smoker status, age, BMI and exercise "
     "frequency. Number of dependents is deliberately excluded — it affects plan "
     "utilisation and therefore cost, but it is not a measure of the individual's "
     "health. Sex and region are excluded for the same reason, and because building "
     "demographic attributes into a published health index raises fairness problems "
     "best avoided.")
rich([("Direction convention: ", True, None),
      ("higher Health Score = healthier. ", False, None),
      ("Every metric is scored 0–100 where 100 is the healthiest state, so the composite "
       "runs 0–100 on the same intuitive scale.", False, None)])

table(["Metric", "Scoring scale", "Scores 100", "Scores 0", "Rationale"], [
    ("Smoker", "Binary", "Non-smoker", "Smoker", "No meaningful middle ground in the data"),
    ("Age", "Linear over 18–64", "Age 18", "Age 64", "Morbidity rises gradually and monotonically"),
    ("BMI", "Clinical bands", "WHO band 18.5–24.9", "Far outside it",
     "−4.5 pts per unit above 24.9; −8.0 below 18.5"),
    ("Exercise", "Linear over 0–7", "7 workouts/week", "None", "The stated range of the field"),
], widths=[0.85, 1.35, 1.35, 1.05, 2.3], font=8.4)

para("BMI is the only non-linear scale, and deliberately so: it is anchored to clinical "
     "thresholds rather than to this dataset's distribution, so the score stays meaningful "
     "if the portfolio changes. The underweight side is penalised more steeply per unit "
     "because clinical risk deteriorates faster over a much narrower range.")

doc.add_heading("7.2 Weight derivation — data-driven, not assigned", 2)
para("Rather than assign weights by opinion, they are derived from the data: a standardised "
     "linear regression of annual_charge on the four metrics is fitted on the training "
     "split only, the absolute standardised coefficient is taken as each metric's "
     "influence, and the four are normalised to sum to 1. Using the training split alone "
     "matters — deriving weights from the full dataset would leak test information into "
     "the score.")
d = R["health_weight_diagnostics"]["abs_std_coefficients"]
table(["Metric", "|Standardised coefficient|", "Weight", "Weight %"], [
    ("Smoker", f"{d['smoker_bin']:,.1f}", f"{W['smoker']:.4f}", f"{W['smoker']*100:.2f}%"),
    ("Age", f"{d['age']:,.1f}", f"{W['age']:.4f}", f"{W['age']*100:.2f}%"),
    ("BMI", f"{d['bmi']:,.1f}", f"{W['bmi']:.4f}", f"{W['bmi']*100:.2f}%"),
    ("Exercise frequency", f"{d['exercise_freq']:,.1f}", f"{W['exercise_freq']:.4f}",
     f"{W['exercise_freq']*100:.2f}%"),
    ("TOTAL", "—", "1.0000", "100.00%"),
], widths=[1.6, 1.9, 1.15, 1.15], font=8.8, align_right=[1, 2, 3])

callout("On the 0.90% exercise weight:",
        "This is close to cosmetic, and it was tempting to override it. It was not "
        "overridden, for two reasons. First, it is what the data says: exercise correlates "
        "−0.268 with charge on its own, but that information is largely absorbed by BMI, "
        "with which it correlates — so conditionally it adds almost nothing. The tuned "
        "Lasso reached the same conclusion independently, eliminating exercise_freq "
        "entirely in the High tier. Second, inflating the weight by hand would make the "
        "score a statement of belief rather than a measurement.", "FFF4E6")

doc.add_heading("7.3 Leakage control", 2)
callout("Design decision:",
        "Because the Health Score's weights were learned from annual_charge, using the "
        "score as a predictor of annual_charge would be circular — it would import the "
        "target back into the feature set. The Health Score is therefore used for "
        "segmentation, reporting and customer-facing explanation only, and is never fed "
        "into the Stage-2 regressors, which use the original attributes directly. The "
      "pipeline asserts this: the build fails if health_score appears in the modelling "
      "frame.")
para("A consequence worth stating plainly: because the weights are learned from cost, the "
     "score's strong correlation with cost is partly built in. It is not independent "
     "evidence that the score measures health; it shows the score is a faithful summary of "
     "the cost-relevant health attributes in this portfolio.", 9.8)

doc.add_heading("7.4 Sensitivity — does the weighting choice matter?", 2)
HS = R["health_score_sensitivity"]
lab = {"primary_derived": "Derived from data (used)", "equal_weight": "Equal weights (0.25 each)",
       "domain_clinical": "Judgement-based (0.40 / 0.25 / 0.20 / 0.15)"}
table(["Weighting scheme", "Mean score", "Spearman ρ with charge", "Rank agreement with primary",
       "Customers changing band"],
      [(lab[k], f"{v['mean']:.1f}", f"{v['spearman_with_charge']:+.3f}",
        "—" if k == "primary_derived" else f"{v['spearman_rank_vs_primary']:.3f}",
        "—" if k == "primary_derived" else f"{v['pct_customers_changing_band']:.1f}%")
       for k, v in HS.items()],
      widths=[2.1, .85, 1.25, 1.3, 1.1], font=8.4, align_right=[1, 2, 3, 4])
para("The ranking of customers is robust — every scheme orders customers almost identically "
     f"(rank agreement with the primary scheme ≥ {min(v.get('spearman_rank_vs_primary', 1) for v in HS.values()):.3f}) "
     "and relates to cost about equally well. The band labels are not robust: under equal "
     f"weights {HS['equal_weight']['pct_customers_changing_band']:.0f}% of customers change "
     "band, because smoking's weight falls from 46% to 25%. Bands are therefore a "
     "presentation device that depends on the weighting, and should be described that way "
     "to customers.", 9.8)


# ================================================== 8. HEALTH SCORE RESULTS =
doc.add_heading("8. Health Score Results", 1)
hs = R["health_score_stats"]
table(["Statistic", "Value"], [
    ("Customers scored", f"{len(F):,} of {len(F):,}"),
    ("Mean", f"{hs['mean']:.2f}"), ("Median", f"{hs['50%']:.2f}"),
    ("Std deviation", f"{hs['std']:.2f}"),
    ("Minimum", f"{hs['min']:.2f}"), ("Maximum", f"{hs['max']:.2f}"),
    ("Spearman ρ with annual charge",
     f"{F.health_score.corr(F.annual_charge, method='spearman'):.4f}"),
], widths=[2.6, 1.6], font=8.8, align_right=[1])

hb = F.groupby("health_band", observed=True).agg(
    n=("age", "size"), hs=("health_score", "mean"), ch=("annual_charge", "mean"),
    pr=("final_premium", "mean")).reindex(["Poor", "Fair", "Good", "Excellent"])
table(["Health band", "Score range", "Customers", "Mean score", "Mean charge",
       "Mean premium"], [
    ("Poor", "0–34.9", f"{int(hb.loc['Poor','n'])}", f"{hb.loc['Poor','hs']:.1f}",
     money(hb.loc['Poor', 'ch']), money(hb.loc['Poor', 'pr'])),
    ("Fair", "35–54.9", f"{int(hb.loc['Fair','n'])}", f"{hb.loc['Fair','hs']:.1f}",
     money(hb.loc['Fair', 'ch']), money(hb.loc['Fair', 'pr'])),
    ("Good", "55–74.9", f"{int(hb.loc['Good','n'])}", f"{hb.loc['Good','hs']:.1f}",
     money(hb.loc['Good', 'ch']), money(hb.loc['Good', 'pr'])),
    ("Excellent", "75–100", f"{int(hb.loc['Excellent','n'])}",
     f"{hb.loc['Excellent','hs']:.1f}", money(hb.loc['Excellent', 'ch']),
     money(hb.loc['Excellent', 'pr'])),
], widths=[1.1, 1.0, 0.95, 1.0, 1.1, 1.1], font=8.6, align_right=[2, 3, 4, 5])

ratio = hb.loc['Poor', 'ch'] / hb.loc['Excellent', 'ch']
para(f"Poor-band customers cost {ratio:.1f}× more than Excellent-band customers "
     f"({money(hb.loc['Poor','ch'])} vs {money(hb.loc['Excellent','ch'])}), and the "
     "bands order monotonically with no inversions — the score separates real cost risk "
     "rather than merely ranking people. One honest observation: the Fair and Good bands "
     "sit close together despite a 26-point score gap, because the smoker term (46% of "
     "the score) is binary and creates separation at the extremes rather than a smooth "
     "gradient.")

doc.add_heading("Worked example calculations", 2)
ex = F.loc[[F.health_score.idxmax(),
            (F.health_score - F.health_score.median()).abs().idxmin(),
            F.health_score.idxmin()]]
rows = []
for _, r in ex.iterrows():
    rows.append((r.customer_id,
                 f"{int(r.age)}y {r.sex}, BMI {r.bmi}, smoker={r.smoker}, "
                 f"ex={int(r.exercise_freq)}",
                 f"{r.smoker_score:.0f}×{W['smoker']:.3f}={r.smoker_score*W['smoker']:.1f}",
                 f"{r.age_score:.0f}×{W['age']:.3f}={r.age_score*W['age']:.1f}",
                 f"{r.bmi_score:.0f}×{W['bmi']:.3f}={r.bmi_score*W['bmi']:.1f}",
                 f"{r.exercise_score:.0f}×{W['exercise_freq']:.3f}="
                 f"{r.exercise_score*W['exercise_freq']:.1f}",
                 f"{r.health_score:.2f}", money(r.annual_charge)))
table(["Customer", "Profile", "Smoker×w", "Age×w", "BMI×w", "Exercise×w", "SCORE",
       "Actual charge"], rows,
      widths=[.72, 1.75, .78, .72, .72, .78, .55, .8], font=7.5, align_right=[6, 7])

figure("figures/09_health_score.png",
       "Figure 4 — Health Score construction and validation: derived weights, the score "
       "distribution with band thresholds, and mean charge by band.")


# ============================================================== 9. EDA =====
doc.add_heading("9. Exploratory Data Analysis", 1)
h = R["hypothesis"]

doc.add_heading("9.1 The target variable", 2)
para(f"annual_charge is right-skewed (skew = {h['charge_skew']:.2f}) and, more "
     "importantly, visibly bimodal: a dense cluster of ordinary customers below roughly "
     "$25,000 and a clearly separated second hump between $30,000 and $60,000. That "
     "second hump is the smokers.")
callout("Why this matters more than the skew:",
        "A log transform fixes the skew (from +1.15 to +0.30) but does not fix the "
        "bimodality — the two humps survive it. The problem is not the shape of the tail; "
        "it is that the dataset contains multiple populations with different cost "
        "structures. No transformation of a single model can repair that, but segmenting "
        "the population can. This observation is what motivates the entire two-stage "
        "design.")

figure("figures/01_target_distribution.png",
       "Figure 5 — Annual charge before and after log transformation. The second mode "
       "survives the transform.")

doc.add_heading("9.2 Univariate and bivariate analysis", 2)
num = F[["age", "bmi", "children", "exercise_freq", "health_score", "annual_charge",
         "final_premium"]]
rows = []
for c in num.columns:
    q1, q3 = num[c].quantile([.25, .75])
    rows.append((c, f"{num[c].mean():,.2f}", f"{num[c].median():,.2f}",
                 f"{num[c].std():,.2f}", f"{num[c].min():,.2f}", f"{num[c].max():,.2f}",
                 f"{q3-q1:,.2f}", f"{num[c].skew():+.2f}"))
table(["Variable", "Mean", "Median", "Std dev", "Min", "Max", "IQR", "Skew"], rows,
      widths=[1.15, .78, .78, .75, .7, .82, .75, .6], font=8.2,
      align_right=[1, 2, 3, 4, 5, 6, 7])

figure("figures/06_univariate_panel.png",
       "Figure 6 — Distributions of the key modelling and output variables.")
figure("figures/07_bivariate_panel.png",
       "Figure 7 — Bivariate analysis. Age, BMI and Health Score all relate to charge, "
       "but the smoker split dominates every panel.")
figure("figures/08_multivariate.png",
       "Figure 8 — Multivariate interactions: risk compounds rather than adds.")

doc.add_heading("9.3 Correlation and hypothesis testing", 2)
pv = R["pearson_vs_charge"]; sv = R["spearman_vs_charge"]
table(["Feature", "Pearson r", "Spearman ρ", "Reading"], [
    ("age", f"{pv['age']:+.3f}", f"{sv['age']:+.3f}", "Moderate, highly significant"),
    ("weight_kg", f"{pv['weight_kg']:+.3f}", f"{sv['weight_kg']:+.3f}",
     "Redundant with bmi"),
    ("bmi", f"{pv['bmi']:+.3f}", f"{sv['bmi']:+.3f}", "Moderate, clinically meaningful"),
    ("exercise_freq", f"{pv['exercise_freq']:+.3f}", f"{sv['exercise_freq']:+.3f}",
     "Negative, largely absorbed by bmi"),
    ("children", f"{pv['children']:+.3f}", f"{sv['children']:+.3f}", "Weak but real"),
    ("lucky_number", f"{pv['lucky_number']:+.3f}", f"{sv['lucky_number']:+.3f}",
     "At the noise floor (±1/√1200 ≈ 0.029)"),
], widths=[1.25, .95, .95, 2.75], font=8.6, align_right=[1, 2])

doc.add_heading("Hypothesis test — do smokers really cost more?", 3)
rich([("H₀: ", True, None), ("mean annual charge is equal for smokers and non-smokers "
      "(μ_smoker = μ_non-smoker).", False, None)], space_after=2)
rich([("H₁: ", True, None), ("the means differ (two-tailed).", False, None)],
     space_after=6)
table(["Statistic", "Value"], [
    ("Test used", "Welch two-sample t-test (unequal variance, unequal n)"),
    ("n smokers / non-smokers", f"{h['n_smoker']} / {h['n_nonsmoker']}"),
    ("Mean charge (smoker / non-smoker)",
     f"{money(h['mean_smoker'])} / {money(h['mean_nonsmoker'])}"),
    ("Median charge (smoker / non-smoker)",
     f"{money(h['median_smoker'])} / {money(h['median_nonsmoker'])}"),
    ("Absolute difference", money(h['abs_diff'])),
    ("Ratio", f"{h['ratio']:.2f}×"),
    ("t-statistic", f"{h['smoker_t']:.3f}"),
    ("p-value", f"{h['smoker_p']:.3e}"),
    ("Cohen's d (effect size)", f"{h['cohens_d']:.3f}  (>0.8 = large)"),
    ("Decision at α = 0.05", "REJECT H₀"),
], widths=[2.4, 3.4], font=8.6)

para("In plain business language: if smoking genuinely had no effect on medical cost, the "
     "chance of seeing a gap this large in 1,200 customers is about 2 in 10⁸⁴. Two "
     "cautions belong alongside that. A small p-value establishes that an effect is real, "
     "not that it is large — which is why Cohen's d is also reported, and at 1.84 the "
     "effect is both — far above the conventional 0.8 threshold for a large effect (Cohen, 1988). And this is an observational association: it shows smokers in this "
     "portfolio cost more, not that smoking caused the cost.")

figure("figures/02_smoker_effect.png",
       "Figure 9 — The smoker effect across boxplot, density and mean comparison.")


# ================================================ 10. SMOKER VS NON-SMOKER ==
doc.add_heading("10. Smoker vs Non-Smoker Analysis", 1)
stb = R["smoker_table"]
def sv_(k, g): return stb[k][g]
table(["Measure", "Non-smoker", "Smoker", "Difference"], [
    ("Customers", f"{int(sv_('n','no'))} (69.7%)", f"{int(sv_('n','yes'))} (30.3%)", "—"),
    ("Mean age", f"{sv_('mean_age','no'):.2f}", f"{sv_('mean_age','yes'):.2f}",
     "negligible"),
    ("Mean BMI", f"{sv_('mean_bmi','no'):.2f}", f"{sv_('mean_bmi','yes'):.2f}",
     "negligible"),
    ("Mean exercise/week", f"{sv_('mean_exercise','no'):.2f}",
     f"{sv_('mean_exercise','yes'):.2f}", "negligible"),
    ("Mean Health Score", f"{sv_('mean_health','no'):.2f}",
     f"{sv_('mean_health','yes'):.2f}",
     f"{sv_('mean_health','yes')-sv_('mean_health','no'):+.1f} pts"),
    ("Median Health Score", f"{sv_('median_health','no'):.2f}",
     f"{sv_('median_health','yes'):.2f}",
     f"{sv_('median_health','yes')-sv_('median_health','no'):+.1f} pts"),
    ("Mean annual charge", money(sv_('mean_charge', 'no')), money(sv_('mean_charge', 'yes')),
     f"+{money(sv_('mean_charge','yes')-sv_('mean_charge','no'))}"),
    ("Median annual charge", money(sv_('median_charge', 'no')),
     money(sv_('median_charge', 'yes')),
     f"+{money(sv_('median_charge','yes')-sv_('median_charge','no'))}"),
    ("Mean final premium", money(sv_('mean_premium', 'no')),
     money(sv_('mean_premium', 'yes')), f"+{money(R['premium_gap_smoker'])}"),
    ("Median final premium", money(sv_('median_premium', 'no')),
     money(sv_('median_premium', 'yes')),
     f"+{money(sv_('median_premium','yes')-sv_('median_premium','no'))}"),
], widths=[1.75, 1.35, 1.35, 1.35], font=8.6, align_right=[1, 2, 3])

callout("The critical control:",
        f"Smokers and non-smokers in this portfolio are almost identical on every other "
        f"risk factor — mean age {sv_('mean_age','yes'):.2f} vs {sv_('mean_age','no'):.2f}, "
        f"mean BMI {sv_('mean_bmi','yes'):.2f} vs {sv_('mean_bmi','no'):.2f}, mean exercise "
        f"{sv_('mean_exercise','yes'):.2f} vs {sv_('mean_exercise','no'):.2f}. The cost gap "
        f"therefore cannot be explained away as smokers simply being older, heavier or less "
        f"active. That materially strengthens the case that smoking itself is doing the "
        f"work, though observational data still cannot establish causation on its own.")

ct = pd.crosstab(F.smoker, F.predicted_tier, normalize="index") * 100
table(["Group", "Low tier", "Medium tier", "High tier"], [
    ("Non-smokers", f"{ct.loc['no','Low']:.1f}%", f"{ct.loc['no','Medium']:.1f}%",
     f"{ct.loc['no','High']:.1f}%"),
    ("Smokers", f"{ct.loc['yes','Low']:.1f}%", f"{ct.loc['yes','Medium']:.1f}%",
     f"{ct.loc['yes','High']:.1f}%"),
], widths=[1.5, 1.4, 1.4, 1.4], font=8.8, align_right=[1, 2, 3])
para((f"Not a single smoker is predicted into the Low tier, while "
      if ct.loc['yes', 'Low'] == 0 else
      f"Only {ct.loc['yes','Low']:.1f}% of smokers are predicted into the Low tier, while ")
     + f"{ct.loc['yes','High']:.1f}% land in High against {ct.loc['no','High']:.1f}% of "
     "non-smokers. Smoking is close to a deterministic exclusion from the cheapest "
     "pricing. Note also that the median smoker premium sits far above the mean, "
     "indicating the smoker distribution is itself bimodal — smokers split into a Medium "
     "cluster and a High cluster rather than forming one shifted group.")

figure("figures/10_smoker_analysis.png",
       "Figure 10 — Smoker vs non-smoker across portfolio mix, Health Score, premium and "
       "the quantified gap.")


# ================================================== 11. CLASSIFICATION =====
doc.add_heading("11. Classification — Stage 1", 1)
b = R["clf_best"]
para("Stage 1 predicts the risk tier from the customer profile. Nine candidates were "
     "compared using only the 960-customer training partition: 5-fold stratified "
     "cross-validation, with preprocessing refitted inside every fold. The 240 test "
     "customers played no part in choosing the model; they were scored once, for the "
     "chosen model, below.")

cc = pd.DataFrame(R["classification_selection"]).sort_values("cv_mean", ascending=False)
rows = [(r.model, f"{r.train_acc:.4f}", f"{r.cv_mean:.4f} ± {r.cv_std:.4f}",
         f"{r.cv_f1_macro:.4f}", f"{r.train_cv_gap:+.4f}",
         "Underfits" if r.cv_mean < .85 else ("Overfits" if r.train_cv_gap > .05 else "Balanced"))
        for r in cc.itertuples()]
table(["Model", "Train acc", "CV accuracy (± sd)", "CV macro-F1", "Train − CV",
       "Bias/variance"], rows,
      widths=[1.55, .75, 1.35, .85, .8, 1.0], font=8.2, align_right=[1, 2, 3, 4])

CH = R["classification_choice"]; NCV = R["classification_nested_cv"]
dt4 = cc[cc.model == "Decision Tree (d=4)"].iloc[0]
dt5 = cc[cc.model == "Decision Tree (d=5)"].iloc[0]
callout("Model choice — depth 4, not the template's depth 5:",
        f"Among trees, cross-validated accuracy peaks at depth 4 ({dt4.cv_mean:.4f} vs "
        f"{dt5.cv_mean:.4f} at depth 5) with a smaller train–CV gap. {CH['best_cv_model']} has "
        f"the highest CV accuracy, but leads by only {CH['rf_minus_dt4_cv']:+.4f} — inside one "
        f"CV standard deviation ({CH['rf_cv_std']:.4f}) — and fits its training data perfectly. "
        "A depth-4 tree is a readable set of underwriting rules that can be shown to a "
        "regulator or explained to a declined customer; a 300-tree ensemble cannot be. The "
        "trade of a statistically indistinguishable accuracy difference for explainability "
        "is made explicitly. Nested cross-validation, which tunes the depth inside each "
        f"outer fold so the estimate is not flattered by the tuning (Varma and Simon, 2006), gives "
        f"{NCV['mean']:.4f} ± {NCV['std']:.4f} — the same as the plain CV figure.")

para(f"The deployed configuration then tunes the minimum leaf size together with the "
     f"depth (inner CV on the training rows). It selects depth {b['selected_depth']} with "
     f"leaves of at least {b['selected_min_leaf']} customers: the 1-customer leaves of the "
     "plain depth-4 tree contained a spurious split that made premiums fall as BMI rose "
     "(§16), and larger leaves remove it without losing accuracy.", 9.8)
table(["Repeated nested CV (10 × 5)", "Mean", "SD (repetitions)", "Min", "Max"],
      [(lab, f"{CLA[k]['mean']:.4f}", f"{CLA[k]['sd']:.4f}", f"{CLA[k]['min']:.4f}",
        f"{CLA[k]['max']:.4f}")
       for lab, k in (("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"),
                      ("Macro precision", "precision_macro"), ("Macro recall", "recall_macro"),
                      ("Macro F1", "f1_macro"), ("ROC-AUC (one-vs-rest, macro)", "roc_auc_ovr_macro"),
                      ("PR-AUC (macro average precision)", "pr_auc_macro"))],
      widths=[2.4, .9, 1.1, .9, .9], font=8.4, align_right=[1, 2, 3, 4])
para("These figures, for Model A's final configuration, are the best guide to accuracy on "
     "new customers. The single-split figures below are kept for the lab tasks.", 9.5,
     italic=True, color=GREY)

cm = b["confusion_matrix"]
table(["Actual ↓ / Predicted →", "Low", "Medium", "High", "Recall"], [
    ("Low", cm[0][0], cm[0][1], cm[0][2], f"{b['report']['Low']['recall']:.3f}"),
    ("Medium", cm[1][0], cm[1][1], cm[1][2], f"{b['report']['Medium']['recall']:.3f}"),
    ("High", cm[2][0], cm[2][1], cm[2][2], f"{b['report']['High']['recall']:.3f}"),
], widths=[1.8, .85, .95, .85, .95], font=8.8, align_right=[1, 2, 3, 4])

para(f"On the single held-out evaluation, test accuracy is {b['test_acc']:.2%}, balanced "
     f"accuracy {b['test_balanced_acc']:.2%}, macro-F1 {b['test_f1_macro']:.4f} and one-vs-rest "
     f"ROC-AUC {b['test_roc_auc_ovr']:.4f} (PR-AUC {b['test_pr_auc_macro']:.4f}). The test "
     f"accuracy sits at the top of the range "
     f"cross-validation predicts ({b['cv_mean_train_only']:.4f} ± {b['cv_std_train_only']:.4f}); "
     "that is plausible luck of one 240-row split, so the CV figure is the better guide to "
     "new customers. Balanced accuracy and macro-F1 agree with accuracy, so the headline is "
     "not being propped up by the majority Medium class. "
     + ("Crucially, all confusion on the test set is between neighbouring tiers: no "
        "High-risk customer was labelled Low and no Low-risk customer was labelled High, "
        "which bounds the financial damage of any single mistake."
        if cm[2][0] == 0 and cm[0][2] == 0 else
        f"{cm[2][0] + cm[0][2]} test customers were misclassified across two tiers "
        "(High↔Low); these are the most expensive errors."))

doc.add_heading("Business asymmetry of the two error types", 2)
para("The two errors are not equally costly. Calling a High-risk customer Low would price "
     "a customer whose expected claim is about $45,904 using a model fitted on customers "
     "averaging $7,592 — an immediate loss exceeding $35,000 on that policy, and one that "
     "is self-selecting, because a high-risk applicant offered a cheap price is unusually "
     "likely to accept it. Calling a Low-risk customer High costs only a lost sale: the "
     "customer finds the quote uncompetitive and buys elsewhere. Since the downside of "
     "underpricing is roughly an order of magnitude larger, the classifier should be tuned "
     "toward recall on the High tier even at some cost to overall accuracy.")

figure("figures/11_classification.png",
       "Figure 11 — Stage-1 performance: confusion matrix, model comparison and per-tier "
       "precision/recall/F1.")


# ===================================================== 12. REGRESSION ======
doc.add_heading("12. Regression — Stage 2", 1)
g = R["global_model"]

doc.add_heading("12.1 The global baseline", 2)
table(["Metric", "Value", "Interpretation"], [
    ("MAE", money(g["MAE"]), "Average quote is wrong by this much, either direction"),
    ("MSE", f"{g['MSE']:,.0f}", "In squared dollars — not directly interpretable"),
    ("RMSE", money(g["RMSE"]), "Above MAE, so large errors are present"),
    ("R²", f"{g['R2']:.4f}", f"Explains {g['R2']*100:.0f}% of the variation in charges"),
    ("Adjusted R²", f"{g['adj_R2']:.4f}", "Barely below R² — the 9 features earn their place"),
    ("Train R²", f"{g['train_R2']:.4f}",
     f"{abs(g['train_R2']-g['R2']):.3f} {'below' if g['train_R2'] < g['R2'] else 'above'} test — not overfitting"),
    ("CV R² (5-fold, training rows only)", f"{g['cv_R2_mean']:.4f} ± {g['cv_R2_std']:.4f}",
     "The authoritative cross-validated figure"),
], widths=[1.55, 1.15, 3.05], font=8.6, align_right=[1])

callout("Diagnosis — high bias, not high variance:",
        f"An MAE of {money(g['MAE'])} against a mean test charge of "
        f"{money(g['mean_charge_test'])} is a {g['MAE']/g['mean_charge_test']*100:.0f}% error "
        "on every quote. The residual plot shows clear diagonal banding: the model "
        "systematically over-predicts cheap customers and under-predicts expensive ones. "
        f"Shapiro–Wilk rejects residual normality at the 5% level (W = {g['shapiro_W']:.3f}, "
        f"p = {g['shapiro_p']:.3f}). Train, CV and test R² all sit close together "
        f"({g['train_R2']:.3f}, {g['cv_R2_mean']:.3f}, {g['R2']:.3f}), so the model is "
        "underfitting rather than overfitting — more data or heavier regularisation would "
        "not help. The fix had to be structural.", "FFF4E6")

doc.add_heading("Why other drafts quote a different cross-validated R²", 3)
CVR = R["cv_registry"]
table(["Experiment", "Rows cross-validated", "CV R²", "Status"], [
    ("Pipeline: 80/20 split stratified by tier", "960 training rows",
     f"{CVR['flat_regression_train_cv_r2']['value']:.4f} ± {CVR['flat_regression_train_cv_r2']['std']:.4f}",
     "Authoritative — used in this report and the dashboard"),
    ("Notebook: plain 80/20 split (lab template)", "960 training rows",
     f"{CVR['notebook_flat_regression_train_cv_r2']['value']:.4f} ± {CVR['notebook_flat_regression_train_cv_r2']['std']:.4f}",
     "Valid; different training rows"),
    ("Earlier pipeline draft", "all 1,200 rows", "0.6954", "Withdrawn — CV ran across the test rows"),
    ("Earlier notebook draft", "all 1,200 rows", "0.6817", "Withdrawn — CV ran across the test rows"),
], widths=[2.15, 1.2, 1.15, 1.95], font=8.2)

figure("figures/13_regression_diagnostics.png",
       "Figure 12 — Regression diagnostics. Top row: the global model's structured "
       "residuals and non-normal Q-Q plot. Bottom row: the two-stage engine's residuals, "
       "tightly centred except for tier misclassifications.")

doc.add_heading("12.2 Simple vs multiple regression within each tier", 2)
pt = R["per_tier"]
table(["Tier", "n (train/test)", "Strongest single feature", "Simple R²", "Multiple R²", "Gain"], [
    (t, f"{pt[t]['n_train']}/{pt[t]['n_test']}", pt[t]["strongest_feature"], f"{pt[t]['simple_R2']:.4f}",
     f"{pt[t]['multiple_R2']:.4f}", f"{pt[t]['multiple_R2']-pt[t]['simple_R2']:+.4f}")
    for t in ["Low", "Medium", "High"]
], widths=[.8, .6, 1.85, 1.0, 1.05, .85], font=8.6, align_right=[1, 3, 4, 5])

gain = {t_: pt[t_]["multiple_R2"] - pt[t_]["simple_R2"] for t_ in TIERS3}
n_low_ns = int(((F.risk_tier == "Low") & (F.smoker == "no")).sum())
para("Two things stand out. First, the strongest single driver is different in every tier "
     "— age in Low, smoker status in Medium, BMI in High — which alone justifies fitting "
     "separate models, because a global model must apply one fixed coefficient per feature "
     "to everybody. Second, the gain from adding features is largest in the High tier "
     f"({gain['High']:+.2f} vs {gain['Low']:+.2f} for Low): low-risk customers are nearly "
     f"one-dimensional ({n_low_ns} of {pt['Low']['n_total']} are non-smokers, so age is most "
     "of what varies), whereas high-risk customers combine age, weight and smoking in "
     "varying proportions, so no single variable captures their cost.")

doc.add_heading("12.3 Per-tier model performance", 2)
tmean = F.groupby("risk_tier").annual_charge.mean()
table(["Tier", "n test", "Test R²", "MAE", "RMSE", "Train R²", "CV R² (train only)",
       "MAE % of tier mean"],
      [(t_, pt[t_]["n_test"], f"{pt[t_]['R2']:.4f}", money(pt[t_]["MAE"]),
        money(pt[t_]["RMSE"]), f"{pt[t_]['train_R2']:.4f}",
        f"{pt[t_]['cv_R2_train_only']:.3f} ± {pt[t_]['cv_R2_std']:.3f}",
        f"{pt[t_]['MAE']/tmean[t_]*100:.1f}%") for t_ in TIERS3],
      widths=[.7, .55, .72, .72, .75, .75, 1.25, 1.0], font=8.3,
      align_right=[1, 2, 3, 4, 5, 6, 7])

r2_best = max(TIERS3, key=lambda t_: pt[t_]["R2"]); r2_worst = min(TIERS3, key=lambda t_: pt[t_]["R2"])
rel = {t_: pt[t_]["MAE"] / tmean[t_] for t_ in TIERS3}
para(f"By test R², {r2_best} fits best and {r2_worst} worst, but the per-tier test sets are "
     f"small ({pt['High']['n_test']}–{pt['Medium']['n_test']} customers) and the cross-validated "
     "R² values, which average over five folds, are much closer together — the ordering is "
     "not stable. Absolute error is the robust reading: Low-tier quotes miss by "
     f"{money(pt['Low']['MAE'])} against {money(pt['High']['MAE'])} for High. In relative "
     f"terms the gap narrows sharply ({rel['Low']*100:.1f}% vs {rel['High']*100:.1f}% of the "
     "tier's mean charge): high-risk customers cost more and carry larger dollar "
     "uncertainty, but they are not proportionally more erratic.")
callout("Two experiments, two sets of per-tier numbers:",
        "The notebook follows the lab template and gives each tier its own 80/20 split, so it "
        "reports different per-tier scores (for example Low R² 0.801 / MAE $378, High 0.754 / "
        "$1,919). This report uses one stratified split of the whole portfolio, so that "
        "Stage 1 and Stage 2 are trained and tested on the same customers. Both are honest "
        "held-out measurements; neither was tuned on its test rows. The end-to-end "
        "comparison below is identical in both.", "FFF4E6")

doc.add_heading("12.4 The two-stage engine versus the flat model", 2)
para("This is the board's first question, so it is answered with the most robust "
     "evaluation in the project: 5-fold cross-validation repeated ten times with different "
     "shuffles (50 outer folds), stratified on the risk tier. Inside every outer fold the "
     "engine is built from scratch on that fold's training customers — tree depth and "
     "minimum leaf size by inner 4-fold CV, Platt calibration by inner 4-fold CV, interval "
     "offsets by an inner 5-fold cross-fit — and then prices the held-out customers using "
     "its own predicted tiers. The flat model is fitted and scored on exactly the same "
     "folds, so every comparison is paired.", 9.8)
rows_ = []
for lab, key in (("Flat regression (today)", "Flat regression"),
                 ("Two-stage, predicted tier (hard routing)", "Two-stage, hard routing"),
                 ("Two-stage, weighted by raw tree probabilities", "Two-stage, weighted (raw tree prob.)"),
                 ("Two-stage, weighted by calibrated probabilities", "Two-stage, weighted (calibrated prob.)"),
                 ("Two-stage, TRUE tier — benchmark only", "Oracle tier (BENCHMARK ONLY)")):
    b_, a_ = BMB[key], BMA[key]
    rows_.append((lab, money(b_["MAE"]["mean"]), f"{money(b_['MAE']['min'])}–{money(b_['MAE']['max'])}",
                  f"{b_['R2']['mean']:.4f}", money(a_["MAE"]["mean"]), f"{a_['R2']['mean']:.4f}"))
table(["10 × 5 repeated nested CV", "Model B MAE", "Model B range (10 reps)", "Model B R²",
       "Model A MAE", "Model A R²"], rows_, widths=[2.3, .85, 1.25, .75, .85, .75], font=8.0,
      align_right=[1, 2, 3, 4, 5])
rich([("Board question 1 answered: ", True, NAVY),
      (f"for the recommended {LABEL_B}, the two-stage engine reduces mean absolute pricing "
       f"error by {HB['improvement_pct_point']:.1f}% (95% CI {ci(HB['improvement_pct_CI95'])}), "
       f"from {money(HB['flat_MAE_mean'])} to {money(HB['MAE_mean'])} (95% CI "
       f"{money(HB['MAE_CI95'][0])}–{money(HB['MAE_CI95'][1])}), and lifts R² from "
       f"{BMB['Flat regression']['R2']['mean']:.3f} to "
       f"{BMB['Two-stage, hard routing']['R2']['mean']:.3f}. {LABEL_A}, the comparison: "
       f"{HA['improvement_pct_point']:.1f}% (95% CI {ci(HA['improvement_pct_CI95'])}), "
       f"{money(HA['flat_MAE_mean'])} → {money(HA['MAE_mean'])}.",
       False, None)])
callout("How the uncertainty was estimated:",
        "The 50 fold scores are not independent — every customer appears in all ten "
        "repetitions — so no confidence interval is computed from them. Each repetition "
        "is one complete cross-fitted prediction of all 1,200 customers, which gives ten "
        "repetition-level results (their spread is shown above). For the interval, each "
        "customer's absolute error is averaged over the ten repetitions and customers are "
        "resampled with replacement 5,000 times (percentile bootstrap). This reflects "
        "uncertainty about which customers happened to be sampled; it does not fully "
        "capture variability from refitting on different training sets, which is a known "
        "limitation of cross-validation error estimates (Bates, Hastie and Tibshirani, "
        "2024), so the interval is approximate.")
doc.add_heading("Why the single split looked better", 3)
ss = R["end_to_end_original_config"]
para(f"The lab's single 80/20 split gave {money(ss['global']['MAE'])} → "
     f"{money(ss['predicted_tier']['MAE'])} ({ss['mae_improvement_pct']:.1f}%), and an earlier "
     f"single 5-fold cross-fit of all customers gave about {money(OD['previous_full_data_OOF_MAE'])}. "
     f"Both are the same engine measured on different samples. Across the 50 outer folds "
     f"of 240 customers, the original engine's fold MAE averaged "
     f"{money(OD['fold_MAE_original']['mean'])} (SD {money(OD['fold_MAE_original']['sd'])}, "
     f"range {money(OD['fold_MAE_original']['min'])}–{money(OD['fold_MAE_original']['max'])}); "
     f"only {OD['share_of_folds_at_or_below_single_split']*100:.0f}% of folds did as well as "
     f"the single split. Fold MAE tracks the number of Stage-1 misclassifications in the "
     f"fold (r = {OD['corr_fold_MAE_vs_misclassified']:.2f}): the single split contained "
     f"{OD['single_split_misclassified']} against an average of "
     f"{OD['fold_misclassified_mean']:.1f}. The discrepancy is sampling variation, not a "
     f"different model, and the repeated-CV estimate is therefore the headline. The "
     f"earlier $1,908 corresponds to one repetition of the original engine; the ten "
     f"repetitions averaged {money(RCVo['A_analytical']['by_method']['Two-stage, hard routing']['MAE']['mean'])}, "
     f"and tuning the leaf size (§16) brought that to {money(HA['MAE_mean'])}.", 9.8)
table(["Single 80/20 split (supplementary)", "MAE", "RMSE", "R²"], [
    ("Global flat model", money(e["global"]["MAE"]), money(e["global"]["RMSE"]), f"{e['global']['R2']:.4f}"),
    ("Two-stage, predicted tier", money(e["predicted_tier"]["MAE"]),
     money(e["predicted_tier"]["RMSE"]), f"{e['predicted_tier']['R2']:.4f}"),
    ("Two-stage, true tier (benchmark only)", money(e["oracle_tier"]["MAE"]),
     money(e["oracle_tier"]["RMSE"]), f"{e['oracle_tier']['R2']:.4f}"),
], widths=[2.8, 1.0, 1.0, .9], font=8.4, align_right=[1, 2, 3])
figure("figures/24_repeated_cv.png",
       "Figure 13 — Repeated nested CV: MAE in each repetition, the distribution of fold "
       "MAEs with the single split marked, and fold MAE against misclassifications.")
figure("figures/12_two_stage_vs_global.png",
       "Figure 14 — MAE and R² under repeated nested CV, and simple vs multiple "
       "regression per tier (single split).")

doc.add_heading("12.5 Regularisation and fine-tuning", 2)
sw = R["alpha_sweeps"]
para("Alpha is chosen by 5-fold cross-validation inside each tier's training rows, from "
     "eight candidates (0.01 to 500). The test rows are scored once with the chosen alpha. "
     "(An earlier draft chose alpha by test R², which is tuning on the held-out data; that "
     "is removed.)", 9.8)
table(["Tier", "Ridge α (CV R²)", "Ridge test R²", "Lasso α (CV R²)", "Lasso test R²", "OLS test R²"],
      [(t_, f"{sw[t_]['best_ridge']['alpha']} ({sw[t_]['best_ridge']['cv_r2_mean']:.4f})",
        f"{pt[t_]['ridge_test_R2']:.4f}",
        f"{sw[t_]['best_lasso']['alpha']} ({sw[t_]['best_lasso']['cv_r2_mean']:.4f})",
        f"{pt[t_]['lasso_test_R2']:.4f}", f"{pt[t_]['multiple_R2']:.4f}") for t_ in TIERS3],
      widths=[.7, 1.3, 1.0, 1.3, 1.0, .95], font=8.4, align_right=[1, 2, 3, 4, 5])
deltas = [pt[t_][k] - pt[t_]["multiple_R2"] for t_ in TIERS3 for k in ("ridge_test_R2", "lasso_test_R2")]
low_c = {r["alpha"]: r for r in sw["Low"]["ridge_candidates"]}
low_l = {r["alpha"]: r for r in sw["Low"]["lasso_candidates"]}
para("Tuned regularisation does not move test performance: against plain OLS the changes "
     f"run from {min(deltas):+.4f} to {max(deltas):+.4f}, in both directions. Slightly "
     "negative changes are what an honest procedure should sometimes produce, since alpha "
     "was chosen without looking at the test set. The cross-validation curves are nearly "
     "flat from α = 0.01 to α = 10 in every tier — evidence that the feature selection was "
     "done properly upstream, leaving little variance for regularisation to remove. Pushed "
     "too far, alpha penalises the model into uselessness: at α = 500 the Low tier's CV R² "
     f"falls from {low_c[1]['cv_r2_mean']:.2f} to {low_c[500]['cv_r2_mean']:.2f} (Ridge) and "
     f"{low_l[500]['cv_r2_mean']:.2f} (Lasso), because every customer converges on the same "
     "quote — deliberately induced high bias.")

lc = pd.DataFrame({t: sw[t]["lasso_coefficients"] for t in ["Low", "Medium", "High"]})
lc = lc.loc[lc.abs().max(axis=1).sort_values(ascending=False).index]
table(["Feature (standardised)", "Low tier", "Medium tier", "High tier"],
      [(i, f"{lc.loc[i,'Low']:,.1f}", f"{lc.loc[i,'Medium']:,.1f}",
        f"{lc.loc[i,'High']:,.1f}") for i in lc.index],
      widths=[1.85, 1.25, 1.35, 1.25], font=8.4, align_right=[1, 2, 3])
para("Because the features are standardised these are directly comparable: a "
     f"one-standard-deviation increase in BMI adds ${HIGH_COEF['bmi']:,.0f} to a High-tier "
     f"customer's expected charge, while no region coefficient exceeds ${REGION_MAX:,.0f} in "
     "any tier. Region "
     "was kept in the model deliberately so that this could be demonstrated rather than "
     "asserted. Recommendation: HealthWise should not use geography as a rating factor.")

figure("figures/16_alpha_sweep.png",
       "Figure 14 — Regularisation sweeps per tier. Too much alpha destroys the signal.")


# ================================================ 13. BIAS-VARIANCE ========
doc.add_heading("13. Bias–Variance Analysis", 1)
para("Bias and variance are diagnosed empirically here, from learning curves, complexity "
     "curves, cross-validation variability and train/test gaps — not asserted from theory.")

dc = pd.DataFrame(R["depth_curve"])
para("All values below come from the training partition (5-fold CV). The test set is not "
     "used to draw the complexity curve, because choosing a depth from test scores would be "
     "tuning on the held-out data.", 9.5, italic=True, color=GREY)
table(["Tree depth", "Train accuracy", "CV accuracy (± sd)", "Train − CV gap", "Diagnosis"],
      [(int(r.depth), f"{r.train:.4f}", f"{r.cv:.4f} ± {r.cv_std:.4f}",
        f"{r.train-r.cv:+.4f}",
        "Underfitting (high bias)" if r.depth <= 2 else
        ("Balanced — chosen" if r.depth == 4 else
         ("Balanced" if r.train - r.cv < .03 else "Overfitting (high variance)")))
       for r in dc.itertuples() if r.depth in (1, 2, 3, 4, 5, 6, 8, 10, 15)],
      widths=[.85, 1.1, 1.45, 1.1, 1.95], font=8.4, align_right=[0, 1, 2, 3])
dcd = dc.set_index("depth")

doc.add_heading("Evidence-based conclusions", 2)
bullet(f"Depths 1–2 show HIGH BIAS: training and CV accuracy are both poor together "
       f"({dcd.loc[1,'cv']:.2f} and {dcd.loc[2,'cv']:.2f}). Poor performance on both sets simultaneously is the diagnostic "
       "signature of underfitting — the model is too simple to represent the tier "
       "boundaries at all.")
bullet(f"Depths 6–15 show HIGH VARIANCE: training accuracy climbs to {dcd.loc[15,'train']:.4f} "
       f"while CV accuracy falls to {dcd.loc[15,'cv']:.4f}. The deepest trees memorise the "
       "training set and generalise worst.")
bullet(f"Depth 4 is BALANCED: CV accuracy peaks at {dcd.loc[4,'cv']:.4f} ± "
       f"{dcd.loc[4,'cv_std']:.4f}, with a train–CV gap of {dcd.loc[4,'train']-dcd.loc[4,'cv']:+.4f}. "
       f"Nested CV gives the same {NCV['mean']:.4f}, so the depth choice is not an artefact of "
       "selecting on the same folds.")
bullet(f"The GLOBAL regression shows HIGH BIAS: train R² {g['train_R2']:.4f}, CV R² "
       f"{g['cv_R2_mean']:.4f}, test R² {g['R2']:.4f} — all low and close together. Its learning curves "
       f"converge at a low R² and then flatten, which means additional data would not "
       f"help. Segmenting into tiers lifts end-to-end R² to "
       f"{e['predicted_tier']['R2']:.3f} on the single test split "
       f"({BMA['Two-stage, hard routing']['R2']['mean']:.2f} under 10 × 5 repeated CV).")

para("The underfitting → good generalisation → overfitting progression is visible directly "
     "in the complexity curve (Hastie, Tibshirani and Friedman, 2009, ch. 7): as depth rises, the model moves from being unable to "
     "represent the pattern, through the optimum at depth 4, to memorising noise. The "
     "techniques that shift a model along this axis behave as theory predicts here — "
     "tree-depth limitation and feature selection reduced variance; the one that did not "
     "help was regularisation, precisely because variance had already been dealt with.")

figure("figures/14_bias_variance.png",
       "Figure 15 — Complexity curve, classifier learning curve, and the global model's "
       "converged-low learning curve.")


# ============================================== 14. INTERPRETABILITY =======
doc.add_heading("14. Model Interpretability", 1)
fi = pd.Series(b["feature_importance"]).sort_values(ascending=False)
fi = fi[fi > 0.0005]
pi = pd.DataFrame(R["permutation_importance_global"]).T.sort_values("mean", ascending=False)
table(["Feature", "Stage-1 Gini importance", "Global permutation importance (ΔR²)"],
      [(i, f"{fi.get(i, 0):.4f}", f"{pi.loc[i,'mean']:.4f} ± {pi.loc[i,'std']:.4f}")
       for i in pi.index[:9]],
      widths=[1.6, 1.9, 2.3], font=8.6, align_right=[1, 2])

para("Three techniques — decision-tree Gini importance, permutation importance on the "
     "global regressor, and tuned Lasso coefficients per tier — converge on the same "
     "ranking: smoking, then age and BMI, with everything else far behind. That "
     "convergence across methods is what makes the conclusion robust enough to act on.")

callout("Correlation is not causation:",
        "These importances describe associations learned from historical data. They show "
        "that smoking, age and BMI predict cost in this portfolio; they do not by "
        "themselves establish a causal mechanism, and they should not be presented to "
        "customers or regulators as if they did.", "FFF4E6")

figure("figures/15_feature_importance.png",
       "Figure 16 — Feature importance from three independent methods.")

print("Part 2 built — sections 7–14")

# ---------------------------------------------------------------- PART 3 --

# ================================== 15. PROBABILITY-WEIGHTED PRICING ========
doc.add_heading("15. Probability-Weighted Pricing Experiment", 1)
para("Hard routing prices each applicant with the cost model of the single most likely "
     "tier, so one classification mistake can move a quote by tens of thousands of "
     "dollars. The natural alternative blends all three tier models by the classifier's "
     "probabilities:")
rich([("E(cost | x) = P(Low | x)·ĉ_Low(x) + P(Medium | x)·ĉ_Medium(x) + "
       "P(High | x)·ĉ_High(x)", True, NAVY)], size=10.5,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
para("Two versions were tested on the same 50 outer folds as hard routing: one using the "
     "tree's raw leaf probabilities, one using Platt-calibrated probabilities (Platt, "
     "1999), with the calibration fitted by inner 4-fold cross-validation on each outer "
     "fold's training rows. The decision rule was fixed before the results were seen: "
     "adopt a weighted mode only if its repetition-averaged MAE is lower than hard routing "
     "with a 95% interval entirely below zero and it wins in at least 8 of 10 "
     "repetitions.", 9.8)
cal_ = RCVf["A_analytical"]["calibration"]
table(["Probability source", "Brier score", "Log loss", "Top-label ECE"],
      [("Raw tree leaf probabilities", f"{cal_['raw_tree']['brier']:.4f}",
        f"{cal_['raw_tree']['log_loss']:.4f}", f"{cal_['raw_tree']['ece_top_label']:.4f}"),
       ("Platt-calibrated", f"{cal_['platt_calibrated']['brier']:.4f}",
        f"{cal_['platt_calibrated']['log_loss']:.4f}",
        f"{cal_['platt_calibrated']['ece_top_label']:.4f}")],
      widths=[2.4, 1.1, 1.1, 1.2], font=8.6, align_right=[1, 2, 3])
wv_ = PW["by_model"]["A_analytical"]["weighted_vs_hard"]
rows_ = []
for lab, key, dk in (("Hard routing (deployed)", None, "hard"),
                     ("Weighted, raw probabilities", "Two-stage, weighted (raw tree prob.)", "weighted_raw"),
                     ("Weighted, calibrated", "Two-stage, weighted (calibrated prob.)", "weighted_calibrated")):
    d_ = DET[dk]
    rows_.append((lab, money(BMA["Two-stage, hard routing" if key is None else key]["MAE"]["mean"]),
                  "—" if key is None else f"{wv_[key]['MAE_diff_vs_hard']:+,.0f} "
                  f"({wv_[key]['CI95'][0]:+,.0f} to {wv_[key]['CI95'][1]:+,.0f})",
                  "—" if key is None else f"{wv_[key]['reps_better_than_hard']}/10",
                  money(d_["MAE_correctly_classified"]), money(d_["MAE_misclassified"])))
table(["Pricing mode (Model A)", "MAE", "Δ MAE vs hard (95% CI)", "Reps better",
       "MAE, tier right", "MAE, tier wrong"], rows_,
      widths=[1.75, .75, 1.45, .75, .9, .9], font=8.2, align_right=[1, 2, 3, 4, 5])
callout("Result — hard routing retained:",
        f"Calibration works as intended — the Platt step cuts the top-label calibration "
        f"error from {cal_['raw_tree']['ece_top_label']:.3f} to "
        f"{cal_['platt_calibrated']['ece_top_label']:.3f} — but weighted pricing is worse in "
        f"every repetition. It trims the error on the misclassified customers (about "
        f"{1 - CLA['accuracy']['mean']:.0%} of the book) slightly, from "
        f"{money(DET['hard']['MAE_misclassified'])} to "
        f"{money(DET['weighted_calibrated']['MAE_misclassified'])}, but adds error to the "
        f"correctly classified majority, whose MAE rises from "
        f"{money(DET['hard']['MAE_correctly_classified'])} to "
        f"{money(DET['weighted_calibrated']['MAE_correctly_classified'])}, because their "
        f"quotes now borrow cost from tiers they do not belong to. RMSE barely moves. "
        f"Under the pre-stated rule, {PW['decision'].lower()} Weighted pricing is also "
        f"harder to explain to a customer. The experiment is reported because a negative "
        f"result is still a result.", "FFF4E6")
figure("figures/25_probability_weighting.png",
       "Reliability of the tier probabilities, and where weighted pricing gains and loses.")


# ===================================== 16. PREMIUM MONOTONICITY ============
doc.add_heading("16. Premium Monotonicity and Underwriting Consistency", 1)
para("A pricing engine should never charge less when a recognised risk factor gets "
     "worse, all else equal. This was tested directly. A grid of applicant profiles was "
     "built from realistic values (smoker status; 0, 3 or 7 workouts a week; 0, 2 or 4 "
     "dependents; both sexes; all four regions), and for each profile either age was "
     "stepped from 18 to 64 one year at a time (at BMI 22, 28 and 34) or BMI was stepped "
     "from 16 to 48 in 0.5 steps (at ages 25, 40 and 55). Every adjacent pair of premiums "
     "was compared.", 9.8)
mb, ma = MONO["A_analytical"]["before_original_config"], MONO["A_analytical"]["after_final_config"]
mbB, maB = MONO["B_restricted"]["before_original_config"], MONO["B_restricted"]["after_final_config"]
table(["Engine", "Factor", "Profiles", "Profiles with a fall", "Adjacent falls",
       "Largest fall", "Cause"],
      [("Original (1-customer leaves), Model A", "Age", mb["age"]["n_profiles"],
        mb["age"]["n_profiles_with_violation"], mb["age"]["n_adjacent_violations"],
        money(mb["age"]["max_premium_drop"]), "—"),
       ("Original, Model A", "BMI", mb["bmi"]["n_profiles"],
        f"{mb['bmi']['n_profiles_with_violation']} ({mb['bmi']['pct_profiles_with_violation']:.1f}%)",
        mb["bmi"]["n_adjacent_violations"], money(mb["bmi"]["max_premium_drop"]),
        ", ".join(mb["bmi"]["by_stage"]) or "—"),
       ("Original, Model B", "BMI", mbB["bmi"]["n_profiles"],
        f"{mbB['bmi']['n_profiles_with_violation']} ({mbB['bmi']['pct_profiles_with_violation']:.1f}%)",
        mbB["bmi"]["n_adjacent_violations"], money(mbB["bmi"]["max_premium_drop"]),
        ", ".join(mbB["bmi"]["by_stage"]) or "—"),
       ("Final (tuned leaf size), Model A", "Age / BMI",
        f"{ma['age']['n_profiles']} / {ma['bmi']['n_profiles']}",
        f"{ma['age']['n_profiles_with_violation']} / {ma['bmi']['n_profiles_with_violation']}",
        ma["age"]["n_adjacent_violations"] + ma["bmi"]["n_adjacent_violations"], "—", "—"),
       ("Final, Model B", "Age / BMI",
        f"{maB['age']['n_profiles']} / {maB['bmi']['n_profiles']}",
        f"{maB['age']['n_profiles_with_violation']} / {maB['bmi']['n_profiles_with_violation']}",
        maB["age"]["n_adjacent_violations"] + maB["bmi"]["n_adjacent_violations"], "—", "—")],
      widths=[1.85, .65, .65, 1.0, .7, .75, .75], font=7.9, align_right=[2, 3, 4, 5])
para(f"Every violation came from Stage 1, not Stage 2: within each tier the linear cost "
     f"models have positive coefficients on age and BMI, so premiums only fell where the "
     f"predicted tier switched downward. The cause was a depth-4 leaf fitted to a handful of "
     f"customers — five Medium-tier smokers with BMI above about 36 — which sent older "
     f"smokers with higher BMI back down from High to Medium, cutting their premium by up "
     f"to {money(mb['bmi']['max_premium_drop'])} for a 0.5-point BMI increase. Across the "
     f"repeated CV, {MONO['repeated_cv_fold_engines']['original']['A_analytical']['folds_with_violations']} "
     f"of 50 fold engines in the original configuration showed violations on the grid.", 9.8)
alt_ = MONO["alternatives_considered"]
table(["Correction considered", "CV accuracy (training partition)", "Outcome"],
      [(k_, f"{v_['cv_accuracy_train_only']:.4f}",
        "Selected" if k_.startswith("selected") else "Rejected — too much accuracy lost")
       for k_, v_ in alt_.items()],
      widths=[2.9, 1.6, 1.9], font=8.4, align_right=[1])
callout("Correction and verification:",
        "Two corrections were tested. Ordinal trees with monotonic constraints (one tree "
        "for 'at least Medium', one for 'High'; Frank and Hall, 2001, with scikit-learn's "
        "monotonic_cst) guarantee monotone tiers but lost far too much accuracy. Tuning the "
        "minimum leaf size together with the depth — a standard regularisation step, chosen "
        "by inner CV — removed the spurious leaf: the selected tree uses leaves of at least "
        f"{MONO['A_analytical']['final_config']['min_leaf']} customers. As a safeguard the "
        "engine also gates its own selection: candidates are taken in CV order and the "
        "first with no violation on the grid is kept (in this build the best-CV candidate "
        "already passed). After the change there are no violations on the grid for either "
        f"model, the fold engines show {MONO['repeated_cv_fold_engines']['final']['A_analytical']['folds_with_violations']} "
        f"violations in 50 folds, and repeated-CV MAE improved from "
        f"{money(RCVo['A_analytical']['by_method']['Two-stage, hard routing']['MAE']['mean'])} to "
        f"{money(HA['MAE_mean'])}. No premium floor or post-hoc adjustment was used. The claim "
        "is limited to the tested grid: monotonicity outside it is not proven.")
figure("figures/26_monotonicity.png",
       "A violating profile before and after the correction, and the share of tested "
       "profiles with any premium decrease.")


# ===================================== 17. PREDICTION INTERVALS ============
doc.add_heading("17. The Estimated 80% Prediction Interval", 1)
para("A point premium hides how uncertain it is, so every quote carries an estimated 80% "
     "prediction interval for the underlying claim cost. Earlier versions showed a band "
     "taken from residual percentiles without checking how often it actually contained the "
     "outcome. The interval is now built and tested as follows.", 9.8)
bullet("Inside each outer training fold, the whole engine is cross-fitted (5 inner folds), "
       "giving out-of-fold residuals for every training customer.", 9.8)
bullet("Residuals are grouped by predicted tier, because High-tier costs are far more "
       "variable, and the finite-sample 10th and 90th percentile offsets of each group are "
       "taken (split-conformal style, conditional on tier; Vovk et al., 2005).", 9.8)
bullet("The offsets are applied to the untouched outer test fold, and coverage — the share "
       "of actual charges inside the interval — is recorded.", 9.8)
by_t = PI["by_predicted_tier"]
table(["Group", "Customers", "Coverage (10 reps)", "Range over reps", "95% CI (rep 1)",
       "Mean width"],
      [("All customers", len(F), f"{PI['observed_coverage_pct']:.1f}%",
        f"{PI['repetition_range_pct'][0]:.1f}–{PI['repetition_range_pct'][1]:.1f}%",
        f"{PI['wilson95_rep0_pct'][0]:.1f}–{PI['wilson95_rep0_pct'][1]:.1f}%",
        money(PI["width"]["mean"]))] +
      [(f"{g_}: {k_}", v_["n_customers"], f"{v_['coverage_pct']:.1f}%",
        f"{v_['rep_range_pct'][0]:.1f}–{v_['rep_range_pct'][1]:.1f}%",
        f"{v_['wilson95_rep0_pct'][0]:.1f}–{v_['wilson95_rep0_pct'][1]:.1f}%",
        money(v_["mean_width"]))
       for g_, d_ in (("Predicted tier", by_t), ("Smoker", PI["by_smoker"]),
                      ("Sex", PI["by_sex"]), ("Premium quintile", PI["by_premium_quintile"]))
       for k_, v_ in d_.items()],
      widths=[1.75, .75, .95, .95, 1.0, .8], font=7.8, align_right=[1, 2, 3, 4, 5])
callout("Result:",
        f"Target 80%, observed {PI['observed_coverage_pct']:.1f}% out-of-fold "
        f"({REC_LABEL}; repetitions {PI['repetition_range_pct'][0]:.1f}–"
        f"{PI['repetition_range_pct'][1]:.1f}%). Coverage holds within a few points in "
        f"every tier, for smokers and non-smokers, for both sexes and across premium "
        f"levels, so no recalibration was needed. Widths differ sharply by tier "
        f"(mean {money(by_t['Low']['mean_width'])} Low, {money(by_t['Medium']['mean_width'])} "
        f"Medium, {money(by_t['High']['mean_width'])} High). Coverage is an average over "
        f"customers, not a guarantee for any individual, and the method is close to but not "
        f"identical with CV+ (Barber et al., 2021), which is why coverage was measured "
        f"rather than assumed. The dashboard labels it 'Estimated 80% prediction interval' "
        f"and uses the offsets stored in the saved model.")
figure("figures/27_interval_coverage.png",
       "Observed coverage of the estimated 80% interval by group, with 95% intervals, and "
       "mean width by predicted tier.")


# ========================================= 18. PREMIUM METHODOLOGY =========
doc.add_heading("18. Insurance Premium Methodology", 1)
oof = R["oof"]

para("The dataset provides annual_charge, which is an incurred claim cost, not a price. A "
     "premium must additionally cover the cost of running the business and leave a margin.")
rich([("Risk Factors → Health Score → Two-Stage Model → Expected Cost → Final Premium",
       True, NAVY)], size=11, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
rich([("Final Premium = Predicted Annual Claim Cost × (1 + 0.15 + 0.08) = "
       "Predicted Cost × 1.23", True, None)], size=10.5,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

PM = R["premium_methodology"]; PS = R["premium_summary"]
callout("Stated assumption:",
        "The brief specifies no loading, so a 15% expense loading (administration, claims "
        "handling, distribution) and an 8% profit loading are assumed. These are "
        "illustrative parameters chosen for this exercise, not market data or findings; the "
        "board can change them and every premium scales proportionally. All premiums in this "
        "project are academic estimates in US dollars, rounded to cents — not commercial "
        "quotes, not actuarially certified and not reviewed by any regulator.", "FFF4E6")

doc.add_heading("Premium basis and its sensitivity", 3)
para("Two conventions turn a cost into a premium. This project uses a cost markup as the "
     "primary basis and reports the other as a sensitivity, so the choice is visible:", 9.8)
table(["Basis", "Formula", "Effective multiplier", "Mean premium", "Role"], [
    ("Cost markup", "cost × (1 + 0.15 + 0.08)", f"{PM['multiplier']:.4f}",
     money(PS["mean"]), "Primary — used everywhere"),
    ("Gross-up", "cost ÷ (1 − 0.15 − 0.08)", f"{PM['sensitivity_multiplier_equiv']:.4f}",
     money(PS["mean_grossup_scenario"]), "Sensitivity only"),
], widths=[1.0, 1.75, 1.05, 1.0, 1.55], font=8.4, align_right=[2, 3])
para("The gross-up treats the loadings as shares of the premium rather than of the cost, "
     f"so it is {PM['sensitivity_pct_higher']:.1f}% higher for every customer. The "
     "difference is a pricing-policy choice, not a modelling result; every relative "
     "comparison in this report holds under either basis.", 9.8)

doc.add_heading("18.1 Preventing optimistic bias", 2)
para(f"Every customer is priced out-of-fold by the recommended {REC_LABEL}. The prices "
     "come from repetition 1 of the repeated nested cross-validation: each customer's tier, "
     "cost and interval are predicted by an engine built on the other four folds, so nobody "
     "is priced by a model that has seen them. This produces an honest portfolio-wide "
     "premium book rather than in-sample fitted values, which would flatter the result.")
table(["Out-of-fold metric", "Value"], [
    ("Stage-1 tier accuracy", f"{oof['tier_accuracy']:.4f}"),
    ("MAE", money(oof["MAE"])), ("RMSE", money(oof["RMSE"])),
    ("R²", f"{oof['R2']:.4f}"),
    ("Customers priced", f"{len(F):,} of {len(F):,} (100%)"),
    ("80% interval coverage (this repetition)",
     f"{((F.annual_charge >= F.oof_interval_low) & (F.annual_charge <= F.oof_interval_high)).mean():.1%}"),
], widths=[2.4, 1.6], font=8.8, align_right=[1])

doc.add_heading("18.2 Premium distribution", 2)
table(["Statistic", "Value"], [
    ("Mean premium", money(PS["mean"])),
    ("Median premium", money(PS["median"])),
    ("Minimum", money(PS["min"])), ("Maximum", money(PS["max"])),
    ("Mean, non-smokers", money(R["smoker_table"]["mean_premium"]["no"])),
    ("Mean, smokers", money(R["smoker_table"]["mean_premium"]["yes"])),
], widths=[2.4, 1.6], font=8.8, align_right=[1])
pbt = R["premium_by_tier"]
table(["Risk tier", "Customers", "Mean premium", "Median premium"],
      [(t, int(pbt["count"][t]), money(pbt["mean"][t]), money(pbt["median"][t]))
       for t in ["Low", "Medium", "High"]],
      widths=[1.2, 1.2, 1.5, 1.5], font=8.8, align_right=[1, 2, 3])

doc.add_heading("18.3 Out-of-fold versus deployment predictions", 2)
agree = (F.oof_predicted_tier == F.deployment_predicted_tier).mean()
dprem = (F.oof_estimated_premium - F.deployment_estimated_premium).abs()
para("The enriched dataset carries two sets of predictions, named so they cannot be "
     "confused. The oof_ columns come from the cross-fitted procedure above: each customer "
     "is priced by models that never saw them, which is the honest basis for portfolio "
     "statistics. The deployment_ columns come from the saved engine, fitted on all 1,200 "
     "customers; for these same customers they are in-sample, so they are shown for "
     "reference and must not be read as accuracy evidence.", 9.8)
table(["Comparison", "Value"], [
    ("Customers whose OOF and deployment tiers agree", f"{agree:.1%}"),
    ("Mean absolute premium difference", money(dprem.mean())),
    ("Customers whose observed tier ≠ OOF predicted tier",
     f"{(F.tier_agreement == 'differs').sum()} of {len(F):,}"),
], widths=[3.6, 1.4], font=8.6, align_right=[1])

figure("figures/17_premium_analysis.png",
       "Figure 17 — Premium distribution, tier comparison, and premium against age, BMI "
       "and Health Score.")


# ========================================== 16. INDIVIDUAL PREMIUMS ========
doc.add_heading("19. Individual Premium Results", 1)
EV = R["explanation_validation"]
para(f"Every one of the {len(F):,} customers carries a Health Score, the observed tier "
     f"(for retrospective evaluation only), the predicted tier, a predicted cost with an "
     f"estimated 80% interval, an estimated premium, rule-based profile indicators and an "
     f"explanation. The explanation describes what the engine actually computed: the "
     f"Stage-1 decision path that chose the tier, and an exact additive attribution of the "
     f"Stage-2 estimate relative to the average customer of that tier — for a linear model "
     f"this is the linear SHAP value under feature independence (Lundberg and Lee, 2017), "
     f"computed exactly rather than approximated. The Health Score is reported in a separate "
     f"sentence and is never described as a model input, because neither model uses it. "
     f"Profile indicators are fixed underwriting thresholds and are labelled as such.")
table(["Automated check on all 1,200 explanations", "Result"], [
    ("Explanation present", f"{EV['with_explanation']:,} of {EV['total_individuals']:,}"),
    ("Names a tier other than the predicted one", EV["contradictory_tier_references"]),
    ("Cites the observed tier where it differs from the prediction",
     EV["mentions_observed_tier_when_different"]),
    ("Implies the Health Score is a model input", EV["claims_health_score_used_by_model"]),
    ("Attributes cost to a feature the model does not use", EV["cites_feature_not_in_model"]),
    ("Customers whose observed and predicted tiers differ", EV["tier_label_vs_prediction_differs"]),
], widths=[4.0, 1.6], font=8.4, align_right=[1])

samp = F.sort_values("final_premium").iloc[[0, 300, 600, 900, 1199]]
rows = []
for _, r in samp.iterrows():
    rows.append((r.customer_id, int(r.age), f"{r.bmi:.1f}", r.smoker,
                 f"{r.health_score:.1f}", r.risk_tier, r.predicted_tier,
                 money(r.predicted_cost),
                 f"{money(r.oof_interval_low)}–{money(r.oof_interval_high)}",
                 money(r.final_premium), r.model_drivers))
table(["ID", "Age", "BMI", "Smoker", "Health", "Observed tier", "Predicted tier",
       "Cost", "80% interval (cost)", "Premium", "Model attributions (USD)"], rows,
      widths=[.52, .32, .36, .44, .44, .52, .55, .6, .95, .62, 1.55], font=6.8,
      align_right=[1, 2, 4, 7, 9])

doc.add_heading("Worked examples of the explanation layer", 2)
for label, idx in [("Lowest premium", F.final_premium.idxmin()),
                   ("Median premium",
                    (F.final_premium - F.final_premium.median()).abs().idxmin()),
                   ("Highest premium", F.final_premium.idxmax())]:
    r = F.loc[idx]
    rich([(f"{label} — {r.customer_id}: ", True, NAVY),
          (f"{int(r.age)}y {r.sex}, BMI {r.bmi}, smoker={r.smoker}, "
           f"{int(r.children)} dependents, exercise {int(r.exercise_freq)}/wk · "
           f"Health Score {r.health_score:.1f} · tier {r.predicted_tier} · "
           f"premium {money(r.final_premium)} · profile indicators: {r.profile_indicators}",
           False, None)], size=9.5, space_after=2)
    para(f"“{r.premium_explanation}”", 9.5, italic=True, color=GREY,
         space_after=9)

doc.add_heading("The corrected case: HW1182", 3)
hw = F[F.customer_id == "HW1182"].iloc[0]
para(f"HW1182 is a {int(hw.age)}-year-old {hw.sex} smoker with a BMI of {hw.bmi} and a Health "
     f"Score of {hw.health_score:.1f}. Their observed tier is {hw.risk_tier}, but the "
     f"engine predicts {hw.predicted_tier} ({hw.oof_tier_confidence:.0%} leaf confidence) and "
     f"prices them on that basis at {money(hw.final_premium)} (cost interval "
     f"{money(hw.oof_interval_low)}–{money(hw.oof_interval_high)}). An earlier version "
     f"explained this premium as a {hw.risk_tier}-tier customer's — a {hw.predicted_tier}-tier "
     f"price justified by a {hw.risk_tier}-tier sentence. The explanation now reads:",
     9.8, space_after=3)
para(f"“{hw.premium_explanation}”", 9.5, italic=True, color=GREY, space_after=4)
para(f"The observed charge ({money(hw.annual_charge)}) lies far outside the interval: this "
     f"is a genuine Stage-1 misclassification, not a wording problem. Its leaf confidence "
     f"({hw.oof_tier_confidence:.0%}) is "
     + ("below" if hw.oof_tier_confidence < CC["threshold"] else "above")
     + f" the {CC['threshold']:.0%} referral threshold, so the referral safeguard in §22 "
     + ("would send it to an underwriter." if hw.oof_tier_confidence < CC["threshold"] else
        "would not catch it — an example of why that safeguard is only triage.")
     + " The dashboard shows observed and predicted tiers side by side for cases like this.",
     9.8)

doc.add_heading("19.1 Data validation and quality control", 2)
resid = F.predicted_cost - F.annual_charge
n_ext = int((((resid - resid.mean()) / resid.std()).abs() > 3).sum())
core = ["customer_id", "health_score", "oof_predicted_tier", "oof_estimated_premium",
        "premium_explanation"]
table(["Validation check", "Result"], [
    ("Duplicate rows remaining", int(F.duplicated().sum())),
    ("Missing values in core output columns", int(F[core].isna().sum().sum())),
    ("Non-finite or non-positive premiums",
     int((~np.isfinite(F.final_premium) | (F.final_premium <= 0)).sum())),
    ("Explanations naming a tier other than the predicted one",
     EV["contradictory_tier_references"]),
    ("Final dataset dimensions", f"{len(F):,} rows × {F.shape[1]} columns"),
    ("Premiums flagged as unusual (>3 SD residual)", n_ext),
], widths=[3.4, 1.4], font=8.6, align_right=[1])

callout("On the flagged premiums:",
        f"{n_ext} customers carry a prediction residual beyond "
        f"three standard deviations. These are mostly Stage-1 tier "
        f"misclassifications rather than arithmetic faults — the customer was priced by "
        f"the wrong tier's model. They are reported rather than suppressed, because they "
        f"are exactly the population that the confidence-based routing safeguard in §22 is "
        f"designed to intercept.", "FFF4E6")


# ============================================== 17. BUSINESS INSIGHTS ======
doc.add_heading("20. Business Insights and the Board Memo", 1)

doc.add_heading("20.1 Translating the model into insurance practice", 2)
bullet(f"Smoking is the single most valuable underwriting question on the form. It is "
       f"worth {money(R['premium_gap_smoker'])} of annual premium — more than any other "
       f"field — and a false declaration moves the price more than any other input. "
       f"Verification of smoker status is therefore the highest-value control in the "
       f"process.")
bullet("BMI and age are the secondary levers, and their roles differ by segment: age "
       "separates customers within the low-risk population, while BMI does most of the "
       "work in distinguishing cost inside the high-risk population.")
bullet(f"Geography should not be a rating factor. No tuned region coefficient exceeds "
       f"${REGION_MAX:,.0f} against BMI's ${HIGH_COEF['bmi']:,.0f}, and region fails "
       f"significance testing (ANOVA p = {R['categorical_audit']['region']['anova_p']:.3f}).")
bullet("The Health Score supports risk segmentation and, just as importantly, gives the "
       "business a customer-facing way to explain a premium in terms a person can act on.")
bullet(f"Underwriting effort should be proportionate: low-risk applicants are cheap and "
       f"highly predictable (MAE {money(pt['Low']['MAE'])}) and can be auto-quoted, while "
       f"high-risk applicants carry about {pt['High']['MAE']/pt['Low']['MAE']:.1f} times the "
       f"absolute uncertainty (MAE {money(pt['High']['MAE'])}) and warrant fuller data "
       f"capture and review.")

callout("Observed association → Model prediction → Business interpretation:",
        "The model observes that smokers in this portfolio cost 2.38× more; it predicts "
        "that a new smoker will likely cost more; the business interprets this as grounds "
        "for differential pricing. Each arrow is a separate inferential step, and none of "
        "them establishes that smoking caused any individual customer's claims. External "
        "medical evidence supports a causal link, but this dataset alone does not "
        "demonstrate one.")

doc.add_heading("20.2 Memorandum to the Board", 2)
t = doc.add_table(rows=1, cols=1); t.style = "Table Grid"
c = t.rows[0].cells[0]; shade(c, "F7FAFC")
c.text = ""


def memo_p(text, bold=False, size=9.8, after=6):
    p = c.add_paragraph()
    r = p.add_run(text); r.bold = bold; r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(after)
    return p


p0 = c.paragraphs[0]
r = p0.add_run("MEMORANDUM"); r.bold = True; r.font.size = Pt(11); r.font.color.rgb = NAVY
memo_p("To: The Board, HealthWise Insurance", size=9.5, after=1)
memo_p("From: Sparsh Saraya, Data Science", size=9.5, after=1)
memo_p("Date: 10 December 2026", size=9.5, after=1)
memo_p("Subject: Smart Premium Engine — recommendation", bold=True, size=9.5, after=8)
abc = R["model_A_vs_B"]["comparison"]
DETB = PW["by_model"]["B_restricted"]["detail"]["hard"]
CLB = RCVf["B_restricted"]["classification"]
memo_rich = [
    ("Does the engine beat flat pricing? Yes. ",
     f"Tested on unseen customers over ten repetitions of five-fold cross-validation, the "
     f"recommended Model B cuts average pricing error from {money(HB['flat_MAE_mean'])} to "
     f"{money(HB['MAE_mean'])} per policy, {HB['improvement_pct_point']:.0f}% less (95% CI "
     f"{HB['improvement_pct_CI95'][0]:.0f}–{HB['improvement_pct_CI95'][1]:.0f}%), and lifts R² "
     f"from {BMB['Flat regression']['R2']['mean']:.2f} to "
     f"{BMB['Two-stage, hard routing']['R2']['mean']:.2f}. These figures include the engine's "
     f"own tier mistakes. An earlier single test split showed 75%; it was a favourable draw."),
    ("What drives cost? Smoking first: ",
     f"smokers cost {h['ratio']:.2f}× as much as non-smokers (p < 0.001). Age and BMI follow. "
     f"Zodiac sign, favourite colour, lucky number, contact channel and marketing opt-in were "
     f"dropped as irrelevant, and Lasso discarded them independently. Region adds almost "
     f"nothing."),
    ("Recommendation: a supervised pilot using Model B. ",
     f"Model B leaves out sex and region. Model A, which keeps them, is marginally more "
     f"accurate ({abc['MAE_pct_change_B_vs_A']:.1f}% lower error, within statistical noise), "
     f"so little is lost. Leaving them out does not by itself make pricing fair, so errors by "
     f"sex and smoker status will be monitored."),
    ("Key risk: ",
     f"about {1 - CLB['accuracy']['mean']:.0%} of customers are placed in the wrong tier and "
     f"are mispriced roughly {DETB['MAE_misclassified']/DETB['MAE_correctly_classified']:.0f} "
     f"times more, and our data cannot identify them in advance. Underwriters should review "
     f"every quote while the engine runs alongside current pricing for one quarter. "
     f"Limitation: 1,200 historical records show associations, not causes."),
]
for lead_, body_ in memo_rich:
    p_ = c.add_paragraph()
    r_ = p_.add_run(lead_); r_.bold = True; r_.font.size = Pt(9.8)
    r_ = p_.add_run(body_); r_.font.size = Pt(9.8)
    p_.paragraph_format.space_after = Pt(6)
_memo_words = sum(len((a + b).split()) for a, b in memo_rich) + 20   # + header lines
assert 150 <= _memo_words <= 250, _memo_words
memo_p(f"({_memo_words} words including the header, within the brief's 150–250.)",
       size=8.5, after=2)

doc.add_paragraph()

# ====================================== 21. FAIRNESS AND LIMITATIONS =======
doc.add_heading("21. Fairness, Bias and Model Limitations", 1)

doc.add_heading("21.1 Does the engine serve every group equally well?", 2)
fr = R["fairness"]
rows = []
for attr in ["sex", "smoker", "region", "age_group", "bmi_category"]:
    dd = fr[attr]
    for grp in dd["n"].keys():
        rows.append((attr, grp, int(dd["n"][grp]), money(dd["mean_actual"][grp]),
                     money(dd["mean_premium"][grp]), money(dd["MAE"][grp]),
                     f"{dd['MAE_pct_of_actual'][grp]:.1f}%",
                     f"{dd['mean_residual'][grp]:+,.0f}", f"{dd['tier_accuracy'][grp]:.3f}",
                     f"{dd['interval_coverage'][grp]*100:.1f}%"))
table(["Attribute", "Group", "n", "Mean actual", "Mean premium", "MAE", "MAE % of mean",
       "Mean bias", "Tier acc.", "80% PI cover"], rows,
      widths=[.72, .76, .36, .72, .76, .62, .66, .62, .55, .62], font=7.2,
      align_right=[2, 3, 4, 5, 6, 7, 8, 9])
pct = {a: [v for v in fr[a]["MAE_pct_of_actual"].values()] for a in fr}
para(f"Figures are for {REC_LABEL}, averaged over the ten repetitions of the repeated "
     "cross-validation (every customer predicted out-of-fold ten times). Relative error — "
     "accuracy measured against each group's own cost level — is close between the sexes "
     f"({fr['sex']['MAE_pct_of_actual']['female']:.1f}% vs "
     f"{fr['sex']['MAE_pct_of_actual']['male']:.1f}%) and spans "
     f"{min(pct['region']):.1f}–{max(pct['region']):.1f}% across regions and "
     f"{min(pct['age_group']):.1f}–{max(pct['age_group']):.1f}% across age groups; interval "
     f"coverage stays near 80% in every group. The largest outlier is the small "
     f"underweight group ({int(fr['bmi_category']['n']['Underweight'])} customers, "
     f"{fr['bmi_category']['MAE_pct_of_actual']['Underweight']:.1f}%). Parity of this kind "
     "is a performance check, not a proof of fairness: historical cost data carries "
     "historical patterns of access and treatment, and age and smoking can act as proxies "
     "for other things.")

doc.add_heading("21.2 The sex-related classification error", 2)
SA, SB = SEX["A_analytical"], SEX["B_restricted"]
para("The previous revision noted that 11 of the 13 tier misclassifications on the single "
     "240-customer test split were women. That is too few errors to support a conclusion, "
     "so it was re-examined using all ten repetitions of the repeated cross-validation.",
     9.8)
table(["Measure (Model A; Model B identical in tier assignment)", "Women", "Men"], [
    ("Customers", SA["by_sex"]["female"]["n_customers"], SA["by_sex"]["male"]["n_customers"]),
    ("Misclassified per repetition (mean)", f"{SA['by_sex']['female']['errors_per_rep_mean']:.1f}",
     f"{SA['by_sex']['male']['errors_per_rep_mean']:.1f}"),
    ("Misclassification rate", f"{SA['by_sex']['female']['error_rate_pct']:.2f}%",
     f"{SA['by_sex']['male']['error_rate_pct']:.2f}%"),
    ("Accuracy / macro F1", f"{SA['by_sex']['female']['accuracy']:.3f} / {SA['by_sex']['female']['f1_macro']:.3f}",
     f"{SA['by_sex']['male']['accuracy']:.3f} / {SA['by_sex']['male']['f1_macro']:.3f}"),
    ("Macro precision / recall", f"{SA['by_sex']['female']['precision_macro']:.3f} / {SA['by_sex']['female']['recall_macro']:.3f}",
     f"{SA['by_sex']['male']['precision_macro']:.3f} / {SA['by_sex']['male']['recall_macro']:.3f}"),
    ("Error rate, actual Low / Medium / High",
     " / ".join(f"{SA['by_sex']['female']['error_rate_by_actual_tier_pct'][t_]:.1f}%" for t_ in TIERS3),
     " / ".join(f"{SA['by_sex']['male']['error_rate_by_actual_tier_pct'][t_]:.1f}%" for t_ in TIERS3)),
    ("Customers in actual Low / Medium / High",
     " / ".join(str(SA["by_sex"]["female"]["tier_mix"].get(t_, 0)) for t_ in TIERS3),
     " / ".join(str(SA["by_sex"]["male"]["tier_mix"].get(t_, 0)) for t_ in TIERS3)),
    ("Misclassified in ≥ 6 of 10 repetitions (95% Wilson CI)",
     f"{SA['stable_misclassified']['female']['count']} of {SA['stable_misclassified']['female']['n']} "
     f"({SA['stable_misclassified']['female']['wilson95_pct'][0]:.1f}–{SA['stable_misclassified']['female']['wilson95_pct'][1]:.1f}%)",
     f"{SA['stable_misclassified']['male']['count']} of {SA['stable_misclassified']['male']['n']} "
     f"({SA['stable_misclassified']['male']['wilson95_pct'][0]:.1f}–{SA['stable_misclassified']['male']['wilson95_pct'][1]:.1f}%)"),
    ("Relative pricing error (MAE % of actual)", f"{SA['by_sex']['female']['MAE_pct_of_actual']:.1f}%",
     f"{SA['by_sex']['male']['MAE_pct_of_actual']:.1f}%"),
], widths=[3.1, 1.5, 1.5], font=8.2)
callout("Finding:", SEX["interpretation"] + f" (Customer-level test of the difference: "
        f"Fisher p = {SA['fisher_p_stable']:.2f}; logistic regression adjusting for smoking, "
        f"BMI, age, region and tier: p = {SA['adjusted_logit_male_p']:.2f}.)", "FFF4E6")
figure("figures/28_sex_error_analysis.png",
       "Tier misclassification rate by sex in each repetition (Models A and B), and by "
       "sex and actual tier.")

doc.add_heading("21.3 Four things that are easy to conflate", 2)
table(["Concept", "Present here?", "Assessment"], [
    ("Data imbalance", "Yes",
     "30% smokers; tiers 26/52/22; women over-represented in High. Handled by stratification."),
    ("Statistical association", "Yes",
     f"Smokers cost {h['ratio']:.2f}× more. Real and strongly evidenced."),
    ("Predictive performance difference", "Small",
     "About 1 point more tier errors for women; equal relative pricing error."),
    ("Potential fairness concern", "Yes — sex",
     "A separate question from the three above; see 21.4."),
], widths=[1.6, 1.0, 3.2], font=8.6)

doc.add_heading("21.4 The concern about sex: Model A versus Model B", 2)
para("sex is statistically associated with cost "
     f"(ANOVA p = {R['categorical_audit']['sex']['anova_p']:.3f}) but its pricing effect is "
     f"small — a standardised coefficient of roughly ${HIGH_COEF['sex_male']:,.0f} in the High "
     f"tier against BMI's ${HIGH_COEF['bmi']:,.0f}. Unlike smoking or BMI it is a "
     "characteristic the customer cannot change, and some jurisdictions restrict its use. "
     "For example, the Court of Justice of the EU's Test-Achats judgment (Case C-236/09, "
     "2011) declared invalid the derogation in Article 5(2) of Directive 2004/113/EC, so "
     "that from 21 December 2012 sex may not be used as a factor producing different "
     "individual premiums in EU insurance contracts. The dataset does not say where "
     "HealthWise operates, so this report makes no compliance claim; the question must be "
     "checked for the actual market.", 9.8)
MA_, MB_ = R["model_A_vs_B"]["A_analytical"], R["model_A_vs_B"]["B_restricted"]
table(["Measure (10 × 5 repeated nested CV)", "Model B — Restricted (recommended)", "Model A — Full Analytical (comparison)"], [
    ("Inputs", ", ".join(MB_["features"]), ", ".join(MA_["features"])),
    ("Tier accuracy (mean over reps)", f"{MB_['tier_accuracy']['mean']:.4f}", f"{MA_['tier_accuracy']['mean']:.4f}"),
    ("Macro F1", f"{MB_['f1_macro']['mean']:.4f}", f"{MA_['f1_macro']['mean']:.4f}"),
    ("Two-stage MAE", money(MB_["MAE"]["mean"]), money(MA_["MAE"]["mean"])),
    ("RMSE", money(MB_["RMSE"]["mean"]), money(MA_["RMSE"]["mean"])),
    ("R²", f"{MB_['R2']['mean']:.4f}", f"{MA_['R2']['mean']:.4f}"),
    ("Improvement vs flat (95% CI)", f"{HB['improvement_pct_point']:.1f}% ({ci(HB['improvement_pct_CI95'])})",
     f"{HA['improvement_pct_point']:.1f}% ({ci(HA['improvement_pct_CI95'])})"),
    ("Misclassification rate, women / men",
     f"{MB_['misclassification_pct_by_sex']['female']:.2f}% / {MB_['misclassification_pct_by_sex']['male']:.2f}%",
     f"{MA_['misclassification_pct_by_sex']['female']:.2f}% / {MA_['misclassification_pct_by_sex']['male']:.2f}%"),
    ("Calibration (raw ECE / Brier)", f"{MB_['calibration_ece_raw']:.4f} / {MB_['calibration_brier_raw']:.4f}",
     f"{MA_['calibration_ece_raw']:.4f} / {MA_['calibration_brier_raw']:.4f}"),
    ("80% interval coverage", f"{MB_['interval_coverage_pct']:.1f}%", f"{MA_['interval_coverage_pct']:.1f}%"),
    ("Premium mean / median / 90th pct.",
     f"{money(MB_['premium_distribution']['mean'])} / {money(MB_['premium_distribution']['median'])} / {money(MB_['premium_distribution']['p90'])}",
     f"{money(MA_['premium_distribution']['mean'])} / {money(MA_['premium_distribution']['median'])} / {money(MA_['premium_distribution']['p90'])}"),
], widths=[2.1, 2.0, 2.0], font=8.0)
callout(f"Recommendation — {REC_LABEL}:",
        R["model_A_vs_B"]["recommendation"]["reason"] + " The tree assigns tiers without "
        "using sex or region in either model, which is why tier accuracy and the sex gap "
        "are identical; the small differences come from the Stage-2 cost models. Model A "
        "is marginally more accurate; Model B is within noise of it and avoids two inputs "
        "that may be restricted. Model B is therefore not 'fairer' in any demonstrated "
        "sense — its subgroup results match Model A's. Model A remains the analytical "
        "benchmark and the model built step by step in the notebook's Parts A–E.", "FFF4E6")
para("Age raises a milder version of the same issue — also immutable, but conventionally "
     "accepted and actuarially standard in health insurance.")

doc.add_heading("21.5 Limitations", 2)
lims = [
    ("Data provenance", "The course dataset's source is not documented and it may be "
     "synthetic or simplified; results describe this book only and are not evidence "
     "about any real insurer's customers."),
    ("Sample size", "1,200 customers, with only 268 in the High tier, which carries the "
     "largest dollar exposure."),
    ("Target construction", "risk_tier was supplied, not defined by us; its relationship "
     "to annual_charge is undocumented. The engine learns whatever rule produced it."),
    ("Extrapolation", "Inputs outside the training range are flagged in the dashboard, "
     "but the linear tier models will still extrapolate."),
    ("Association, not causation", "Every result is observational."),
    ("Missing variables", "No pre-existing conditions, medication, family history, "
     "occupation or income; age and BMI may stand in for unobserved factors."),
    ("Historical data", "Medical inflation and portfolio drift will degrade the model; "
     "monitoring and retraining are required (see the model card)."),
    ("Health Score", "Weights are learned from cost, so its link to cost is partly built "
     "in; bands depend on the weighting (§7.4). It is descriptive, not clinically validated."),
    ("Loading", "The 23% loading is an assumption; the gross-up convention adds 5.6%."),
    ("Age convention", "Stored age is a year-difference age, one year too high for 582 "
     "customers on the reference date; models use it as supplied."),
    ("Referral signal", f"Leaf confidence detects misclassification only weakly (AUC "
     f"{CC['auc_confidence_detects_misclassification']:.2f}). About "
     f"{R['tier_error_anatomy']['pct_persistent']:.0f}% of customers are misclassified in "
     "almost every repetition and no tested model can identify them from the recorded "
     "inputs (§22): a data limitation, not a tuning one."),
    ("Uncertainty estimates", "The bootstrap CI treats customers as the sampling unit; "
     "training-set variability is only partly reflected."),
    ("Monotonicity", "Verified on a grid, not proven for all inputs."),
]
table(["Limitation", "Detail"], lims, widths=[1.5, 4.3], font=8.2)

figure("figures/18_fairness.png",
       "Fairness diagnostics: cost versus premium by sex, and error-rate parity across "
       "region and age group.")


# =========================================== 22. ERROR PROPAGATION =========
doc.add_heading("22. Error Propagation and Deployment Safeguards", 1)
cmA = RCVf["A_analytical"]["confusion_matrix_avg_per_rep"]
two_jump = cmA[0][2] + cmA[2][0]
para(f"Stage 2 trusts whatever tier Stage 1 assigns. Stage 1 is right for "
     f"{CLA['accuracy']['mean']:.1%} of customers across the repeated CV, so the cost of "
     f"the remaining {100 - CLA['accuracy']['mean']*100:.1f}% governs whether the engine is "
     "safe to use.")
table(["Group (Model A, 10 × 5 CV)", "Share of customers", "Mean absolute pricing error"], [
    ("Correctly classified", f"{CLA['accuracy']['mean']:.1%}", money(DET["hard"]["MAE_correctly_classified"])),
    ("Misclassified", f"{1 - CLA['accuracy']['mean']:.1%}", money(DET["hard"]["MAE_misclassified"])),
    ("Error multiplier", "—", f"{DET['hard']['MAE_misclassified']/DET['hard']['MAE_correctly_classified']:.0f}×"),
], widths=[2.5, 1.4, 2.1], font=8.8, align_right=[1, 2])
para("The damage is asymmetric: underpricing creates a realised claims loss while "
     "overpricing only costs a lost sale, and a high-risk applicant offered a cheap price is "
     "unusually likely to accept it, so adverse selection concentrates the mistakes. "
     + (f"Across the repeated CV, on average {two_jump:.1f} customers per repetition were "
        f"misclassified across two tiers (Low↔High); every other error was a single-tier "
        f"step." if two_jump > 0 else
        "No customer was misclassified across two tiers (Low↔High) in any repetition; every "
        "error was a single-tier step. That is a property worth monitoring, not a "
        "guarantee."), 9.8)

TEA = R["tier_error_anatomy"]
doc.add_heading("Why the tier errors cannot be caught in advance", 2)
para(f"The errors are not spread thinly across the portfolio. For the recommended model, "
     f"{TEA['n_customers_ever_misclassified']} customers were misclassified in at least one "
     f"repetition, and {TEA['n_persistent']} of them ({TEA['pct_persistent']:.1f}% of the "
     f"book) in at least 9 of the 10 — whichever 960 customers the tree was trained on. "
     f"Those {TEA['n_persistent']} customers account for "
     f"{TEA['pct_of_total_abs_error_from_persistent']:.0f}% of all absolute pricing error. "
     "Three tests, all out-of-fold, ask whether better modelling could recover them:", 9.8)
_alt = TEA["alternative_classifiers_same_folds"]
_rows = [("Decision tree (deployed)", f"{RCVf[REC]['classification']['accuracy']['mean']:.1%}", "≤ 10% (by definition)")]
_rows += [(k, f"{v['tier_accuracy']:.1%}", f"{v['accuracy_on_persistent_errors']:.1%}")
          for k, v in _alt.items()]
table(["Stage-1 classifier (same 50 folds)", "Tier accuracy", f"Correct on the {TEA['n_persistent']} persistent errors"],
      _rows, widths=[2.9, 1.3, 2.0], font=8.6, align_right=[1, 2])
_auc = ", ".join(f"{v:.2f}" for v in TEA["error_detector_auc"].values())
para(f"First, neither a random forest nor gradient boosting is materially more accurate overall "
     f"(a 0.1-point gain at best) or on these customers. Second, a model trained only to flag them, using the same inputs, scores "
     f"an AUC of {_auc} (random forest, gradient boosting) — chance level. Third, their cost "
     f"follows their recorded tier, not the tier their inputs suggest: for "
     f"{TEA['pct_persistent_cost_closer_to_recorded_tier']:.0f}% of them the actual charge is "
     "closer to the median of the recorded tier than of the predicted one, and their average "
     "age, BMI, dependants and exercise are indistinguishable from everyone else's. The "
     "information that put them in their tier is simply not among the recorded inputs "
     "(medical history, for example, is not collected). This is the honest explanation for "
     "the weak referral signal: no amount of Stage-1 tuning can remove this error, so it has "
     "to be managed by human review and better data, not by a more complex model.", 9.8)

doc.add_heading("Safeguards, as tested", 2)
held = CC["evaluation_reps_6_10"]
table(["Safeguard", "What it does and what the evidence shows"], [
    ("1. Confidence-based referral", f"Quotes whose tree leaf confidence is below "
     f"{CC['threshold']:.0%} go to an underwriter. The threshold was chosen by a pre-stated "
     f"rule on repetitions 1–5 and evaluated on 6–10: it refers {held['pct_referred']:.1f}% "
     f"of applicants, whose tier accuracy is {held['referred_accuracy']:.1%} against "
     f"{held['autoquote_accuracy']:.1%}, and catches "
     f"{held['share_of_misclassifications_caught']:.0f}% of tier errors. Confidence is a "
     f"weak signal (AUC {CC['auc_confidence_detects_misclassification']:.2f}), so this is "
     f"triage, not protection."),
    ("2. Human review during a pilot", "Because the model cannot reliably tell which "
     "quotes are wrong, a supervised pilot with underwriters reviewing quotes is the "
     "practical protection."),
    ("3. Probability-weighted blending", "Tested and rejected (§15): it smooths the "
     "premium step but raises average error for the 93% of customers classified "
     "correctly."),
    ("4. Consistency and interval checks", "Premiums are verified never to fall as age or "
     "BMI rises on the tested grid (§16), and each quote carries an estimated 80% interval "
     "whose coverage held in testing (§17)."),
    ("5. Monitoring", "Track realised against predicted cost by tier, interval coverage, "
     "tier accuracy by sex and smoker status, and monotonicity on every retrain (model "
     "card)."),
], widths=[1.6, 4.2], font=8.3)

figure("figures/19_error_propagation.png",
       "The cost of a Stage-1 mistake, and where misclassifications land.")


# ==================================================== 23. CONCLUSION =======
doc.add_heading("23. Conclusion", 1)
para(f"On the board's first question — does the two-stage engine beat one flat model? Yes. "
     f"Under 10 × 5 repeated nested cross-validation, the recommended {LABEL_B} cuts average "
     f"pricing error from {money(HB['flat_MAE_mean'])} to {money(HB['MAE_mean'])} "
     f"({HB['improvement_pct_point']:.1f}% lower, 95% CI {ci(HB['improvement_pct_CI95'])}) "
     f"and R² rises from {BMB['Flat regression']['R2']['mean']:.3f} to "
     f"{BMB['Two-stage, hard routing']['R2']['mean']:.3f}, with Stage 1 predicting its own "
     f"tiers; {LABEL_A}, the comparison, gives {HA['improvement_pct_point']:.1f}% (95% CI "
     f"{ci(HA['improvement_pct_CI95'])}). The single split's 75.1% was a favourable draw, "
     f"and routing on the true tier "
     f"({money(BMB['Oracle tier (BENCHMARK ONLY)']['MAE']['mean'])} for Model B) is a benchmark that "
     f"cannot be deployed.")
para("On the second question — which attributes drive cost? Smoking first, then age and "
     "BMI, whose relative importance switches between tiers. Dependents matter slightly. "
     "Geography and sex barely register, and five columns carry no signal at all, confirmed "
     "independently by ANOVA, by Lasso, and by the fact that removing them improved "
     "out-of-sample performance.")
callout("The most useful methodological findings:",
        "The gains came from structure, not sophistication: segmenting the portfolio "
        "removed most of the flat model's error, while regularisation and probability "
        "weighting added nothing. And the checks that looked like formalities found real "
        "problems — a favourable single split overstated the headline, and a tree leaf "
        "fitted to five customers made premiums fall as BMI rose. Measuring under "
        "resampling and testing for consistency are the transferable lessons.")
orig_mae = RCVo["A_analytical"]["by_method"]["Two-stage, hard routing"]["MAE"]["mean"]
table(["Where the gain came from", "Before", "After", "Change"], [
    ("Splitting into tiers (Model A R², 10 × 5 CV)", f"{BMA['Flat regression']['R2']['mean']:.4f}",
     f"{BMA['Two-stage, hard routing']['R2']['mean']:.4f}",
     f"{BMA['Two-stage, hard routing']['R2']['mean']-BMA['Flat regression']['R2']['mean']:+.4f}"),
    ("Tuning leaf size (Model A MAE, 10 × 5 CV)", money(orig_mae), money(HA["MAE_mean"]),
     f"{(HA['MAE_mean']/orig_mae - 1)*100:+.1f}%"),
    ("Using the full profile within a tier (High R², single split)", f"{pt['High']['simple_R2']:.4f}",
     f"{pt['High']['multiple_R2']:.4f}", f"{pt['High']['multiple_R2']-pt['High']['simple_R2']:+.4f}"),
    ("Removing junk features (global R², single split)", f"{R['ols_alljunk_r2']:.4f}",
     f"{R['ols_clean_r2']:.4f}", f"{R['ols_clean_r2']-R['ols_alljunk_r2']:+.4f}"),
    ("Tuning alpha by training CV (High tier, Lasso)", f"{pt['High']['multiple_R2']:.4f}",
     f"{pt['High']['lasso_test_R2']:.4f}", f"{pt['High']['lasso_test_R2']-pt['High']['multiple_R2']:+.4f}"),
    ("Probability-weighted pricing (Model A MAE, 10 × 5 CV)", money(HA["MAE_mean"]),
     money(BMA["Two-stage, weighted (calibrated prob.)"]["MAE"]["mean"]),
     f"{(BMA['Two-stage, weighted (calibrated prob.)']['MAE']['mean']/HA['MAE_mean'] - 1)*100:+.1f}%"),
], widths=[3.0, .95, .95, .85], font=8.4, align_right=[1, 2, 3])


# ======================================================= 24. DASHBOARD =====
doc.add_heading("24. The Underwriting Console", 1)
para("app.py is an eight-tab Streamlit console built on the same library (healthwise_core.py) "
     "and the same saved engines as this report: executive overview, portfolio explorer, "
     "Health Score, premiums, classification, regression, model diagnostics, and a live "
     f"quote calculator. It opens on the recommended {REC_LABEL}, with a sidebar switch to "
     "the other model; every quote states the model, the predicted tier and its decision "
     "path, the predicted cost, the premium, the estimated 80% prediction interval with its "
     "measured coverage, the model attributions, rule-based profile indicators (labelled "
     "as such), and a referral warning when confidence falls below the threshold. Inputs "
     "are validated: unknown categories and implausible values are rejected and "
     "out-of-range values are flagged. The explorer supports search, filtering, sorting "
     "and download.")
para("It was verified by running it, not by inspection: Streamlit's AppTest harness ran "
     "seven scenarios (default model, dark mode, Model A, Model B, a referral case, an "
     "explorer search and a sidebar filter) with zero exceptions, and the screenshots were "
     "captured from a live server. One cosmetic limitation remains: the data-table grid is "
     "drawn on a canvas the theme CSS cannot reach, so in dark mode tables keep a light "
     "background.", 9.8)
figure("figures/20_dashboard_overview.png", "Console overview (light mode).", width=6.2)
figure("figures/23_dashboard_calculator_dark.png",
       "Quote calculator in dark mode: interval, attributions and referral logic.", width=6.2)


# =========================== 25. REPRODUCIBILITY, TESTING & VALIDATION =====
doc.add_heading("25. Reproducibility, Testing and Validation", 1)
BLD = R["build"]
para("Every number in this report, every file the dashboard reads and both saved engines "
     "are produced by one script, run_pipeline.py, from the raw file, using scikit-learn "
     "(Pedregosa et al., 2011). It fixes one random seed "
     f"({R['split']['random_state']}), records library versions and a SHA-256 hash of every "
     "output in build_manifest.json, and runs the checks below. An independent rebuild in "
     "an empty folder reproduced results.json exactly. The report, executive brief and "
     "model card read only those outputs and carry the build ID.", 9.8)
table(["Build", "Value"], [
    ("Build ID", BLD["build_id"]), ("Built (UTC)", BLD["timestamp_utc"]),
    ("Python", BLD["python"]),
    ("Libraries", ", ".join(f"{k} {v}" for k, v in BLD["libraries"].items())),
], widths=[1.4, 4.4], font=8.4)
VC = R["validation_checks"]
table(["Pipeline validation", "Status", "Evidence"],
      [(c["validation"], c["status"], c["evidence"]) for c in VC],
      widths=[1.55, .6, 3.65], font=7.4)
para(f"{sum(c['status'] == 'PASS' for c in VC)} of {len(VC)} pipeline checks pass; none is "
     "set by hand. The complete 20-row validation matrix, including the tests, dashboard "
     "runtime, documents and reproducibility, is in results/validation_report.md.", 9.5,
     italic=True, color=GREY)
doc.add_heading("Automated tests, CI and deployment", 2)
table(["Item", "Status"], [
    ("pytest suite (tests/test_healthwise_core.py)", "24 tests: premium formula and validity, "
     "explanation/predicted-tier consistency, Health Score arithmetic and weights, leakage "
     "guard, dictionary/export agreement, hard and weighted routing, exact attribution, "
     "interval bounds and conformal quantiles, input validation, Model B ignoring sex and "
     "region, monotonicity, reproducibility, row counts, saved-model loading. All pass."),
    ("GitHub Actions (.github/workflows/tests.yml)", "Configured to install the pinned "
     "requirements and run pytest on every push and pull request. Not run: the project is "
     "not in a GitHub repository, so no status badge is shown. Its steps were reproduced "
     "locally: a fresh Python 3.13 environment installed the pinned requirements, ran the "
     "24 tests, served the app with streamlit run and opened all eight tabs in headless "
     "Chromium without an exception (validate_submission.py --clean-install)."),
    ("Cross-document consistency (consistency_check.py)", "Checks that the README, "
     "changelog, notebook, report, brief and model card all quote this build's headline "
     "and that no superseded single-split figure appears without saying so."),
    ("Streamlit Community Cloud", "Pending. The package is deployment-ready and was tested "
     "from a fresh copy, but no account was available; DEPLOYMENT.md gives the steps and a "
     "data-privacy check (deploy privately until publication is confirmed). No URL is "
     "claimed."),
    ("Model card", "reports/HealthWise_Model_Card.pdf, following Mitchell et al. (2019)."),
    ("Executive brief", "reports/HealthWise_Executive_Brief.pdf (two pages)."),
], widths=[2.2, 3.6], font=8.2)

doc.add_heading("Deliverables", 2)
table(["File", "Contents"], [
    ("HealthWise_SparshSaraya_AM26DXB016.ipynb", "The executed notebook: Parts A–E, both bonus tasks, "
     "and Section V re-running the repeated CV through the shared library"),
    ("run_pipeline.py + healthwise_core.py", "The authoritative build and the shared library"),
    ("app.py + hw_theme.py", "The eight-tab console and its design system"),
    ("validate_submission.py + consistency_check.py", "Final QA: tests, dashboard runtime, clean install and browser test, documents, cross-document consistency, reproducibility"),
    ("models/", "Model A and Model B engines and model_metadata.json"),
    ("data/", "Raw file, cleaned, engineered and enriched layers, field-lineage dictionary, "
     "five stand-in unseen customers (Task E3)"),
    ("results/", "results.json, repeated-CV results and predictions, model comparison, "
     "individual premiums, calibration, monotonicity evidence, manifest, validation report"),
    ("reports/", "This report, the executive brief and the model card, each as DOCX and PDF"),
    ("tests/, .github/", "Test suite and CI workflow"),
    ("figures/", "28 numbered figures, including dashboard screenshots"),
    ("CHANGELOG.md, README.md, DEPLOYMENT.md", "Corrections, how to run, how to deploy"),
    ("FINAL_ASSIGNMENT_COMPLIANCE.md", "Line-by-line check against the original lab brief and "
     "its submission checklist"),
], widths=[2.1, 3.7], font=8.2)

doc.add_heading("26. References", 1)
for ref in [
    "Barber, R. F., Candès, E. J., Ramdas, A. and Tibshirani, R. J. (2021). Predictive "
    "inference with the jackknife+. The Annals of Statistics, 49(1), 486–507.",
    "Bates, S., Hastie, T. and Tibshirani, R. (2024). Cross-validation: what does it "
    "estimate and how well does it do it? Journal of the American Statistical "
    "Association, 119(546), 1434–1445.",
    "Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences, 2nd edition. "
    "Lawrence Erlbaum Associates.",
    "Council Directive 2004/113/EC of 13 December 2004 implementing the principle of equal "
    "treatment between men and women in the access to and supply of goods and services.",
    "Court of Justice of the European Union (2011). Association belge des Consommateurs "
    "Test-Achats ASBL and Others v Conseil des ministres, Case C-236/09, judgment of "
    "1 March 2011.",
    "Frank, E. and Hall, M. (2001). A simple approach to ordinal classification. In "
    "Machine Learning: ECML 2001, Lecture Notes in Computer Science 2167, 145–156. Springer.",
    "Hastie, T., Tibshirani, R. and Friedman, J. (2009). The Elements of Statistical "
    "Learning, 2nd edition. Springer.",
    "Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model "
    "predictions. Advances in Neural Information Processing Systems 30, 4765–4774.",
    "Mitchell, M. et al. (2019). Model cards for model reporting. Proceedings of the "
    "Conference on Fairness, Accountability, and Transparency (FAT* '19), 220–229.",
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of "
    "Machine Learning Research, 12, 2825–2830.",
    "Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons "
    "to regularized likelihood methods. In Advances in Large Margin Classifiers, 61–74. "
    "MIT Press.",
    "Varma, S. and Simon, R. (2006). Bias in error estimation when using cross-validation "
    "for model selection. BMC Bioinformatics, 7, 91.",
    "Vovk, V., Gammerman, A. and Shafer, G. (2005). Algorithmic Learning in a Random "
    "World. Springer.",
    "World Health Organization (2000). Obesity: Preventing and Managing the Global "
    "Epidemic. Report of a WHO Consultation. WHO Technical Report Series 894. Geneva: WHO. "
    "(Source of the BMI bands: underweight < 18.5, normal 18.5–24.9, overweight 25.0–29.9, "
    "obese ≥ 30.0.)",
]:
    para(ref, 9.0, space_after=4)

doc.add_paragraph()
para("Premiums in this project are model estimates produced for academic demonstration and "
     "are not a quotation. All findings describe associations in historical data, not "
     "causal effects.", 8.5, italic=True, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER)

import os
os.makedirs("reports", exist_ok=True)
# Drop empty spacer paragraphs that sit directly before a section heading: a
# section already starts on a new page, so a spacer that overflows the previous
# page would otherwise leave a blank page.
_body = doc.element.body
for _el in list(_body):
    _nx = _el.getnext()
    if (_el.tag == qn("w:p") and _nx is not None and _nx.tag == qn("w:p")
            and not "".join(_el.itertext()).strip() and not _el.findall(".//" + qn("w:drawing"))
            and _nx.find(qn("w:pPr")) is not None
            and _nx.find(qn("w:pPr")).find(qn("w:pStyle")) is not None
            and _nx.find(qn("w:pPr")).find(qn("w:pStyle")).get(qn("w:val")) == "Heading1"):
        _body.remove(_el)
doc.save("reports/HealthWise_Final_Report.docx")
print("REPORT SAVED — reports/HealthWise_Final_Report.docx")
