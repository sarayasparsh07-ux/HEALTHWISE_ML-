# HealthWise — Pre-refinement Audit (Phase 1)

Audit of the submission folder as it stood after the previous revision
(5 November 2026, headline "$6,167 → $1,535, 75.1%"), carried out before any
change in this revision. The ZIP referred to in the refinement prompt was not
attached separately; the audit was run on the latest version of the folder that
produced `HealthWise_Final_Submission.zip`.

Each row names the issue, the file(s), the action taken and how the fix was
validated. Validation evidence is in `results/validation_report.md` and
`results/results.json` (build ID on every document).

## A. Duplicated or conflicting implementations

| # | Issue found | File(s) | Action | Validation |
|---|---|---|---|---|
| 1 | Two-stage fitting and pricing implemented separately in the pipeline, the notebook and the dashboard | `run_pipeline.py`, notebook S2/S3, `app.py` | One class, `healthwise_core.TwoStageEngine`, now fits, prices, explains and produces intervals; all three call it | Notebook Section V asserts its repeated-CV numbers equal `results.json`; pytest `test_saved_models_load_and_predict` |
| 2 | `EXPENSE_RATIO` / `PROFIT_MARGIN` block defined twice | `healthwise_core.py` | Duplicate removed | pytest `test_premium_formula_cost_markup` |
| 3 | Static `DATA_DICTIONARY` in the core library disagreed with the exported dictionary | `healthwise_core.py`, `data/data_dictionary.csv` | Replaced by `build_field_lineage()` generated from the data | "Dataset schema" check: dictionary rows marked `in_enriched` equal the 37 exported columns |
| 4 | `explain_premium()` (rule text) and per-quote explanations in the app used different logic | `healthwise_core.py`, `app.py` | Replaced by `explain_quote()` (model attributions) + `profile_indicators()` (rule-based, labelled as such) | 1,200/1,200 explanations validated, 0 contradictions; pytest `test_attributions_are_exactly_additive` |
| 5 | Old report files `HealthWise_Report_Sparsh_Saraya.*` alongside the new report | `reports/` | Removed; single `HealthWise_Final_Report` | ZIP listing |
| 6 | Dead logging / CHANGELOG-writing code in the pipeline | `run_pipeline.py` | Removed | Pipeline log |

## B. Leakage and statistical validity

| # | Issue found | File(s) | Action | Validation |
|---|---|---|---|---|
| 7 | One preprocessor object shared by the classifier and the three tier regressions (refitting one refitted all) | `run_pipeline.py` (old) | Each pipeline gets a cloned, fixed-category encoder | `make_preprocessor()` now called once per model (code review); all 50 repeated-CV folds fit cleanly |
| 8 | Encoder learned categories from the data: a tier subset with no smokers crashed (`unknown categories ['yes']`) or silently dropped a column | `healthwise_core.py` | Categories fixed to the valid domain (`VALID_CATEGORIES`), `handle_unknown="error"` | Repeated CV completes all 50 folds; pytest `test_validation_rejects_unknown_category` |
| 9 | Headline rested on one 80/20 split | `run_pipeline.py`, report, app, README | 10 × 5 repeated nested CV (shared splits across models); single split kept as supplementary | "Repeated nested CV" check; report §12.4 |
| 10 | Classifier depth tuned on one split; minimum leaf size fixed at 1 | `run_pipeline.py` | Depth × leaf chosen by inner 4-fold CV in every outer fold, gated by monotonicity | `selection_` recorded per fold |
| 11 | Blanket `warnings.filterwarnings("ignore")` | `run_pipeline.py`, `make_figures.py` | Removed; underlying warnings fixed | Pipeline log: 0 warnings from project code |
| 12 | No measure of uncertainty on the headline | report, app | Customer-level bootstrap CI; repetition range; folds not treated as independent | `repeated_cv_results.csv` |

## C. Model behaviour

| # | Issue found | File(s) | Action | Validation |
|---|---|---|---|---|
| 13 | Premium could fall as BMI rose (leaf of 5 customers switching tier) | `healthwise_core.py` | Leaf-size grid + monotonicity gate; monotone ordinal tree tested and rejected (accuracy loss) | "Monotonicity" check: 0 violations on the tested grid, both models; pytest `test_premium_monotone_in_age_and_bmi` |
| 14 | Hard routing never compared with probability-weighted pricing | `healthwise_core.py` | Raw and Platt-calibrated weighting tested inside each fold | Hard kept: calibrated weighting +$360 MAE, worse in 10/10 reps |
| 15 | Quotes had no uncertainty statement | `healthwise_core.py`, `app.py` | Tier-conditional split-conformal 80% interval from cross-fitted residuals | Coverage 80.5% out-of-fold; by tier, sex and smoker status 78.7–81.7%; pytest `test_conformal_quantiles_finite_sample` |
| 16 | Referral rule (80% confidence) became vacuous after leaf tuning | `run_pipeline.py`, `app.py` | Pre-stated threshold rule selected on reps 1–5, evaluated on 6–10 → 85% | `confidence_calibration.json` |
| 17 | Sex error difference described without counts or significance | report, app | Counts, denominators, per-rep persistence, Fisher and adjusted logit tests, per-tier rates | `sex_error_analysis` in `results.json`; report §21.2 |
| 18 | Model A vs B compared on different splits | `run_pipeline.py` | Same 50 folds, paired bootstrap; decision rule stated before results | B recommended (CI −0.41% to +1.08%) |

## D. Artefacts, documentation and QA

| # | Issue found | File(s) | Action | Validation |
|---|---|---|---|---|
| 19 | Column counts 25 / 27 / 32 quoted in different places | dictionary, report, README | Field-lineage dictionary (raw → retained → transformed → derived → dropped → feature → output); schemas written by the pipeline | "Dataset schema" check |
| 20 | `date_of_birth` exported in the enriched file | `run_pipeline.py`, notebook E1 | Removed from every export; age reconciled from DOB inside the pipeline only | "Age reconciliation" check |
| 21 | No automated tests or CI | — | `tests/test_healthwise_core.py` (24 tests), `.github/workflows/tests.yml` | pytest run by `validate_submission.py`; CI "Not run" (no repository) |
| 22 | No deployment record | — | `DEPLOYMENT.md` with privacy check; status Pending; no URL quoted | Validation report row 16 |
| 23 | No executive brief or model card | — | `build_brief_and_card.py` → 2-page brief, 1-page card (PDF + DOCX) | Page count and build ID checked |
| 24 | Notebook outputs could drift from the pipeline | notebook | Notebook re-executed top to bottom; Section V cross-checks `results.json` | "Notebook execution" row |
| 25 | No end-to-end QA record | — | `validate_submission.py` → `results/validation_report.md` (20-row matrix) | The report itself |
