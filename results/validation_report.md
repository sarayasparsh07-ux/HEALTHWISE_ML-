# HealthWise — Validation Report

Build `e03ec86e02a3` · 2026-11-06T08:56:03Z · Python 3.13.18 · scikit-learn 1.9.1

**18 of 20 required validations pass.** A row is PASS only when its evidence was produced by an executed check: pipeline rows by `run_pipeline.py`, the rest by `validate_submission.py`. Rows that could not be verified here say so.

| # | Validation | Status | Evidence |
|---|---|---|---|
| 1 | Dataset cleaning | **PASS** | 1203 raw -> 3 exact duplicates removed -> 1200 clean; 36 missing values median-imputed; 0 remain |
| 2 | Dataset schema | **PASS** | enriched 1200 x 37; dictionary 43 fields, 37 flagged in the export = its columns exactly; five stage schemas recorded |
| 3 | Health Score | **PASS** | weights sum to 1.000000; range 10.15-99.87; absent from every model's inputs |
| 4 | Classification leakage prevention | **PASS** | selection, depth/leaf tuning and calibration on the 960 training rows (single split) and inside each outer training fold (repeated CV); test scored once |
| 5 | Regression leakage prevention | **PASS** | every Ridge/Lasso alpha (global + 3 tiers) is the training-fold CV argmax; candidate CV mean and sd recorded |
| 6 | Repeated nested CV | **PASS** | 50 outer folds (10 x 5); every customer scored once per repetition; identical splits for flat, two-stage, Model A and Model B; improvement 71.1% (95% CI 67.6-74.4%) |
| 7 | Two-stage cross-fitting | **PASS** | each outer-fold engine is fitted only on that fold's training rows; routing uses the predicted tier; the oracle column is labelled BENCHMARK |
| 8 | Probability-weighted pricing | **PASS** | weighted (calibrated) vs hard: +367 MAE (95% CI +308 to +427); decision: Hard routing retained. |
| 9 | Monotonicity | **PASS** | 81 adjacent premium decreases before correction -> 0 after, over 864 Model A profiles and the Model B grid |
| 10 | Prediction interval coverage | **PASS** | target 80%; observed 80.5% out-of-fold (repetitions 80.1-80.8%) |
| 11 | Individual explanations | **PASS** | 1200/1200 present; 0 contradict the predicted tier; 0 cite the observed tier; 0 imply the Health Score is a model input; 0 cite features absent from B_restricted |
| 12 | Model A/B comparison | **PASS** | same 50 splits; B vs A MAE +0.32% (95% CI -0.41 to +1.08); recommended B_restricted |
| 13 | Pytest suite | **PASS** | 24 passed, 0 failed, 0 skipped (tests/test_healthwise_core.py) |
| 14 | GitHub Actions | **Not run** | workflow configured (push + pull_request: pinned install, pytest); it has not run because the project is not in a GitHub repository - no badge is shown; its install-and-test steps were reproduced locally in a fresh environment and passed (see 'Clean install and browser test') |
| 15 | Dashboard runtime | **PASS** | Streamlit AppTest: 7 scenarios (default (recommended model), light, dark mode, Model A, Model B, borderline applicant (referral path), explorer search, sidebar filter: smokers only); 0 exceptions, 0 error messages; 8 tabs rendered each time |
| 16 | Streamlit deployment | **Pending** | deployment-ready (pinned requirements, relative paths, app tested from a fresh unzip); not deployed: no Streamlit Community Cloud account access from this environment - see DEPLOYMENT.md |
| 17 | Executive brief | **PASS** | reports/HealthWise_Executive_Brief.pdf: 2 page(s) (required 2); build ID e03ec86e02a3 present |
| 18 | Model card | **PASS** | reports/HealthWise_Model_Card.pdf: 1 page(s) (required 1); build ID e03ec86e02a3 present |
| 19 | Report synchronization | **PASS** | reports/HealthWise_Final_Report.pdf: 53 pages; contains build ID and the build's headline and coverage figures: {'e03ec86e02a3': True, '71.1%': True, '80.5%': True} |
| 20 | Reproducibility | **PASS** | independent rebuild in an empty folder: 0 values in results.json differ beyond floating-point rounding (build timestamps and file paths excluded); 587 value(s) differ only by floating-point rounding (largest relative difference 1.7e-09: /permutation_importance_global/sex_male/mean = 0.0013048832084512907 vs 0.0013048832084512723) |

## Additional checks

| Validation | Status | Evidence |
|---|---|---|
| Age reconciliation | **PASS** | exact DOB arithmetic at 2026-06-30; 582 of 1200 differ from stored age by 1 year |
| Premium calculations | **PASS** | 1200/1200 premiums finite, positive, = cost x 1.23 |
| Notebook execution | **PASS** | 67 code cells executed top to bottom in one run (sequential execution counts), 0 errors |
| Cross-document consistency | **PASS** | 6 documents (README, CHANGELOG, notebook markdown, report, brief, model card) quote the current headline; 0 superseded single-split figures appear without a qualifier |
| Clean install and browser test | **PASS** | fresh Python 3.13.18 virtual environment: pinned requirements installed (ok); pytest 24 passed in 15.22s; app served by `streamlit run` and all 8/8 tabs opened in headless Chromium with no exception or JavaScript error - the steps of the GitHub Actions workflow, reproduced locally |

## Dataset schemas

| Stage | Rows | Cols |
|---|---:|---:|
| 1_raw | 1203 | 17 |
| 2_cleaned | 1200 | 17 |
| 3_engineered | 1200 | 28 |
| 4_modelling | 1200 | 11 |
| 5_enriched | 1200 | 37 |

Stage column counts differ by design. The dictionary lists every field that exists at ANY stage (so it has more rows than the enriched file has columns) and flags, field by field, where each one appears. The fields flagged in_enriched match the enriched file's columns exactly. Earlier packages quoted 25 (notebook export), 27 and 32 (an older enriched file and a hand-written dictionary); those files are superseded.
