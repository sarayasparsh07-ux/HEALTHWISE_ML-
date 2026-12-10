# HealthWise — Final Assignment Compliance

**Source checked:** the original lab brief, `HealthWise_Lab_STUDENT.md` ("HealthWise Insurance —
Building a Smart Premium Engine", Machine Learning — MAIB, 35 marks), read in full from the
first line to the last, including the setup cell, every task's code and Reflection questions,
both bonus tasks, the marking rubric and the submission checklist.

**Checked against:** the executed notebook `HealthWise_SparshSaraya_AM26DXB016.ipynb`, the
report `reports/HealthWise_Final_Report` (its §2 compliance matrix and the sections cited),
`app.py`, `models/`, `data/` and the validation report. Each row names the evidence actually
found, not the topic it resembles. Results build `e03ec86e02a3`; checked 10 December 2026.

**Status key:** **Pass** — implemented and evidenced in the files. **Pending** — depends on an
item outside the submission (stated in the row). No requirement is marked Fail.

**Summary:** 61 requirements checked — 60 Pass, 1 Pending (Task E3 needs the instructor's
unseen-customer file, which had not been issued). Four deviations from the brief were found
and corrected in this revision (rows 44, 54, 57 and 61; see the table at the end).

---

## 1. General instructions and setup

| # | Original assignment requirement | Implementation | Evidence / file | Status |
|---|---|---|---|---|
| 1 | Use the exact `healthwise.csv` provided | Raw file loaded unmodified (1,203 × 17); never overwritten — cleaned data is written to separate files | Notebook A1 (`Shape: (1203, 17)`); `data/healthwise.csv`; manifest hash in `results/build_manifest.json` | Pass |
| 2 | Submit the completed notebook with **every code cell run and its output visible** | Notebook executed top to bottom in one run: 67 code cells, sequential execution counts, 0 errors | Notebook; validation report row "Notebook execution" | Pass |
| 3 | Reflection answers inline, in markdown cells, for every task | A Reflection cell follows every task A1–E3 and both bonus tasks; each numbered question is answered | Notebook (Reflection A1 … E3, Bonus 1, Bonus 2) | Pass |
| 4 | Submit a working GUI app (Part E) | Streamlit `app.py` (eight tabs incl. the Quote calculator) | `app.py`; validation report rows "Dashboard runtime" and "Clean install and browser test" | Pass |
| 5 | Work through the parts in order | Notebook order A1 → A8 → B1–B3 → C1–C5 → D → E1–E3 → Bonus; supplementary and validation sections come after | Notebook structure table (first cell) | Pass |
| 6 | Make and justify every `# YOUR CHOICE` / `# TODO` decision | Imputation (A2), columns dropped (A4, A6), classifier (B1), single strongest feature (C2), alpha (C4) — each justified in the matching Reflection | Notebook A2, A4, A6, B1, C2, C4 | Pass |
| 7 | One fixed `random_state` everywhere | `RANDOM_STATE = 42` set in the setup cell and used in every split, model and resampling | Notebook setup cell; `healthwise_core.RANDOM_STATE`; reproducibility row of the validation report (independent rebuild: 0 differing values) | Pass |
| 8 | Setup imports (numpy, pandas, matplotlib, seaborn, scipy, sklearn models and metrics) | All imported in the setup cell | Notebook setup cell | Pass |

## 2. Part A — Foundations

| # | Original assignment requirement | Implementation | Evidence / file | Status |
|---|---|---|---|---|
| 9 | A1: load, print shape, head, info, describe | Shape (1203, 17), head, `info()`, `describe(include="all")` | Notebook A1 | Pass |
| 10 | Reflection A1 (rows/columns and unit; numeric vs categorical; suspicious columns) | Answers 1–3 | Notebook Reflection A1 | Pass |
| 11 | A2: count and drop duplicates; report missing values; impute `bmi` and `exercise_freq` | 3 exact duplicates removed (1,203 → 1,200); 18 missing `bmi` and 18 missing `exercise_freq`, median-imputed; 0 remaining | Notebook A2; report §5 | Pass |
| 12 | Reflection A2 (duplicates removed and why dangerous; missing columns and counts; justify median) | Answers 1–3 (plus a fourth on the invalid-value audit) | Notebook Reflection A2 | Pass |
| 13 | A3: charge histogram with skew; charge by smoker; charge by tier; tier counts | Histogram + KDE (skew 1.151), smoker and tier boxplots, tier value counts | Notebook A3 (figures shown) | Pass |
| 14 | Reflection A3 (skew and its implication; smoker gap; tier balance) | Answers 1–3 | Notebook Reflection A3 | Pass |
| 15 | A4 Step 1: reason about each column's plausibility | Business reasoning for every column | Notebook A4, Reflection A4 | Pass |
| 16 | A4 Step 2: numeric correlations with the target and categorical spread | Pearson and Spearman with p-values; spread per categorical plus one-way ANOVA and smallest group size | Notebook A4 tables | Pass |
| 17 | A4 Step 3: drop the identifier and the columns judged irrelevant | Dropped `customer_id`, `favorite_color`, `zodiac_sign`, `lucky_number`, `preferred_contact`, `marketing_opt_in` | Notebook A4 output (`Dropped as identifier/irrelevant`) | Pass |
| 18 | Reflection A4 (columns dropped and why; `lucky_number` correlation; the zodiac spread trap; overlap noted for A6) | Answers 1–4; zodiac 17.5% spread across 12 small groups shown to be noise (ANOVA p = 0.822) with a confidence-interval plot | Notebook Reflection A4; report §6 | Pass |
| 19 | A5: Welch t-test smokers vs non-smokers; Pearson age–charge | t = 24.083, p = 2.27e-84 (plus Mann-Whitney and Cohen's d = 1.84); age r = 0.410, p = 6.9e-50 | Notebook A5 | Pass |
| 20 | Reflection A5 (H₀/H₁; decision at α = 0.05 in business language; what age adds) | Answers 1–3 | Notebook Reflection A5 | Pass |
| 21 | A6: `age_from_dob`; bmi–weight and age–DOB correlations; VIF; heatmap | bmi–weight r = 0.9865; age–year-difference age r = 1.0 (exact-age audit added); VIF bmi 37.84 / weight 37.80; heatmap shown | Notebook A6 | Pass |
| 22 | Reflection A6 (correlations; VIF > 5/10 and worst pair; keep/drop per pair) and update `df_model` | Answers 1–3; `weight_kg` and `date_of_birth` dropped; VIF after: all ≤ 2.51 | Notebook A6 (`Dropped as redundant`) | Pass |
| 23 | A7: one-hot encode `sex`, `smoker`, `region` with `drop_first=True` | `get_dummies(..., drop_first=True)` | Notebook A7 | Pass |
| 24 | Reflection A7 (`drop_first`; under- vs overfitting with business consequences; low-train/high-test diagnosis) | Answers 1–3 | Notebook Reflection A7 | Pass |
| 25 | A8: Lasso on the full feature set **including** the junk columns, alphas 10/100/400/800 | Junk-inclusive set (29 columns); the four required alphas plus 1,500 | Notebook A8 | Pass |
| 26 | Reflection A8 (which features survive; does R² fall; agreement with the manual audit) | Answers 1–3 | Notebook Reflection A8 | Pass |

## 3. Part B — Stage 1 classification

| # | Original assignment requirement | Implementation | Evidence / file | Status |
|---|---|---|---|---|
| 27 | B1: build a classifier of `risk_tier` with a stratified 80/20 split | Decision tree (depth 4) chosen after comparing candidates on training-partition CV; stratified split (tier shares preserved) | Notebook B1 | Pass |
| 28 | Reflection B1 (classifier choice; why `stratify`) | Answers 1–2 | Notebook Reflection B1 | Pass |
| 29 | B2: accuracy, confusion matrix, classification report | Accuracy 0.9458; confusion matrix; per-tier precision/recall/F1 | Notebook B2 | Pass |
| 30 | Reflection B2 (test accuracy; most-confused tiers; High→Low vs Low→High business risk) | Answers 1–3 | Notebook Reflection B2 | Pass |
| 31 | B3: train vs test accuracy | Train 0.9323, test 0.9458, plus 5-fold CV | Notebook B3 | Pass |
| 32 | Reflection B3 (size of gap; over/under/well-fitted) | Answers 1–2 | Notebook Reflection B3 | Pass |

## 4. Part C — Stage 2 regression

| # | Original assignment requirement | Implementation | Evidence / file | Status |
|---|---|---|---|---|
| 33 | C1: one global linear regression; MAE, RMSE, R² | MAE $5,698, RMSE $7,518, R² 0.691 (plus adjusted R² and CV) | Notebook C1 | Pass |
| 34 | Reflection C1 (record the benchmark; how good one model looks) | Answers 1–2 | Notebook Reflection C1 | Pass |
| 35 | C2: simple (single strongest feature, chosen from evidence) vs multiple regression in the High tier | Strongest feature per tier derived from within-tier correlations; High: simple R² 0.129 vs multiple 0.754 | Notebook C2 | Pass |
| 36 | C2: repeat for the Low tier and compare the jump | Built for all three tiers | Notebook C2 table | Pass |
| 37 | Reflection C2 (R² improvement; High vs Low jump and why; does every feature deserve credit) | Answers 1–3 | Notebook Reflection C2 | Pass |
| 38 | C3: regression within each tier and the combined two-stage result | Per-tier R²/MAE (Low 0.801, Medium 0.767, High 0.754); combined result; the end-to-end version using Stage 1's predicted tiers is added | Notebook C3 | Pass |
| 39 | Reflection C3 (fill in the Global vs Two-stage table; board question 1 with the MAE improvement; best/worst tier) | Answers 1–3, including the filled table; repeated-CV restatement noted | Notebook Reflection C3 | Pass |
| 40 | C4: Ridge and Lasso alpha sweep (0.01 … 200) per tier; choose an alpha; Lasso coefficients | The seven required alphas plus 500, for every tier; alpha chosen by training-fold CV rather than test R²; tuned coefficients shown | Notebook C4 | Pass |
| 41 | Reflection C4 (best alpha and too-large alpha; strongest drivers and region; why regularise after cleaning) | Answers 1–3 | Notebook Reflection C4 | Pass |
| 42 | C5: complete the model ladder (simple, multiple, Ridge, Lasso) | Ladder for the High tier with the global model for reference | Notebook C5 | Pass |
| 43 | Reflection C5 (the ladder; where the biggest gain came from) | Answers 1–2 | Notebook Reflection C5 | Pass |

## 5. Part D — Board memo

| # | Original assignment requirement | Implementation | Evidence / file | Status |
|---|---|---|---|---|
| 44 | Memo of **150–250 words** to the HealthWise board | 229 words including the header (corrected in this revision — see the deviations table) | Notebook Part D; report §20.2 (same text, word count asserted when the report is built) | Pass |
| 45 | Memo answers: does the engine beat the flat model, citing the MAE/R² improvement | $6,181 → $1,794 (71%, 95% CI 67–74%), R² 0.70 → 0.89 (repeated nested CV, Model B) | Notebook Part D | Pass |
| 46 | Memo answers: top three drivers and the columns dropped as irrelevant | Smoking, age, BMI; the five irrelevant columns named | Notebook Part D | Pass |
| 47 | Memo answers: deploy or not, and one risk or limitation | Supervised pilot using Model B; key risk (tier misclassification) and a limitation stated | Notebook Part D | Pass |

## 6. Part E — Deployment

| # | Original assignment requirement | Implementation | Evidence / file | Status |
|---|---|---|---|---|
| 48 | E1: save the trained two-stage model using an sklearn `Pipeline` (encoder + model): one classifier and three tier regressors | Notebook saves its pipeline bundle; the pipeline saves `models/healthwise_model.joblib` (Model A) and `models/healthwise_model_restricted.joblib` (Model B), each with one classifier, three regressors and fixed-category encoders | Notebook E1 (`notebook_outputs/healthwise_model_notebook.joblib`); `models/`; pytest `test_saved_models_load_and_predict` | Pass |
| 49 | Reflection E1 (same encoder at train and predict time; why one classifier plus three regressors) | Answers 1–2 | Notebook Reflection E1 | Pass |
| 50 | E2: build the app (Streamlit or ipywidgets) around the two-stage `predict()` — Stage 1 tier, then that tier's regressor | Streamlit `app.py`; the Quote calculator runs Stage 1 then the predicted tier's regressor; the notebook also demonstrates `predict()` | `app.py`; Notebook E2 | Pass |
| 51 | E2: the premium **recalculates live** when an input changes (e.g. smoker, children) | Streamlit reruns on every widget change; demonstrated in the notebook (smoker → yes: Low → Medium, +$11,928) and checked by automated runtime tests | Notebook E2; validation report "Dashboard runtime" | Pass |
| 52 | E2 bonus: CSV upload for batch scoring with download | "Upload applicants (CSV)" scores every row and offers "Download scored file" | `app.py` (batch scoring) | Pass |
| 53 | Reflection E2 (screenshot or pasted output of a prediction; Low-risk customer switched to smoker; which single change moves the premium most) | Answers 1–3; Q1 uses the permitted "paste the output" route; dashboard screenshots are in the report (§24) and `figures/20–23` | Notebook Reflection E2; report §24 | Pass |
| 54 | E3: score the **instructor's** unseen customers, apply the change the instructor names, report updated premiums in the table | The instructor's file had not been issued. Five stand-in profiles (`data/test_customers.csv`) were scored and a change applied to each; the table is completed and clearly labelled as stand-ins. The loader reads `test_customers.csv` next to the notebook first, so the instructor's file can be scored by re-running the three E3 cells | Notebook E3 (status note, table) | **Pending** — instructor's file and named parameter change |
| 55 | Reflection E3 (were predictions reasonable; did the adjusted premium move as expected) | Answers 1–2 for the stand-in customers; must be refreshed with the instructor's customers | Notebook Reflection E3 | Pass (for the stand-ins) |

## 7. Bonus tasks

| # | Original assignment requirement | Implementation | Evidence / file | Status |
|---|---|---|---|---|
| 56 | Bonus 1: consequence of a High customer priced as Low, and a safeguard | Cost of a Stage-1 error quantified (≈18× the normal error); safeguards proposed and tested in Section V | Notebook Bonus 1; report §22 | Pass |
| 57 | Bonus 2: when to use PCA and its trade-off, **in three sentences** | A three-sentence answer now leads the cell; the longer discussion follows as supporting detail (corrected in this revision) | Notebook Bonus 2 | Pass |

## 8. Submission checklist

| # | Original assignment requirement | Implementation | Evidence / file | Status |
|---|---|---|---|---|
| 58 | Audited and dropped useless and redundant columns, with justification | 5 irrelevant + identifier (A4) and 2 redundant (A6), each justified; Lasso cross-check (A8) | Notebook A4, A6, A8 | Pass |
| 59 | Saved model (`healthwise_model.joblib`) and app (`app.py`) included and run | Both included; app run from a fresh environment in a real browser | `models/healthwise_model.joblib`; `app.py`; validation report | Pass |
| 60 | Unseen-customer results table (E3) filled in | Filled for the stand-in profiles (see row 54) | Notebook E3 | Pass (stand-ins; see row 54) |
| 61 | Files named `HealthWise_<YourName>_<RollNo>.ipynb` (+ `app.py`) | Notebook renamed from `HealthWise_Final_Notebook.ipynb` to `HealthWise_SparshSaraya_AM26DXB016.ipynb` (corrected in this revision); `app.py` already correct | Folder root | Pass |

---

## Deviations found and corrected in this revision

| Row | What the brief asks | What the previous submission had | Correction |
|---|---|---|---|
| 44 | Board memo of 150–250 words | About 480 words | Rewritten to 229 words with the same three answers; the same memo appears in the report, whose build fails if the count leaves 150–250 |
| 57 | Bonus 2 answer in three sentences | About ten sentences | A three-sentence answer added at the top; the detail kept beneath it |
| 61 | `HealthWise_<YourName>_<RollNo>.ipynb` | `HealthWise_Final_Notebook.ipynb` | Renamed; every reference updated |
| 54 | Instructor's unseen customers | Notebook printed "Loaded instructor file" for the project's own stand-in profiles | Message and table now state that the profiles are stand-ins; status recorded as Pending |

## Items that cannot be verified from the submission

- **Task E3 with the instructor's data** — depends on a file that has not been issued (row 54).
- **The roll number in the file name** — taken from the student's recorded coursework ID
  (AM26DXB016); confirm it matches the ID the course uses.
- **The brief's dataset description** says "~1,200 rows, 16 columns" but its own table lists
  17 columns, and the supplied file has 17. The submission reports the file as supplied
  (1,203 × 17); this is a note about the brief, not a gap in the work.
- **The "/30 scheme" note in the rubric** is the instructor's choice and needs no action.

Work that goes beyond the brief (repeated nested CV, Model A vs Model B, prediction
intervals, monotonicity checks, Health Score, fairness analysis, tests, executive brief and
model card) is listed in report §2 under "Supplementary project requirements"; it does not
replace any requirement above.
