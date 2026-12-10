# CHANGELOG

## Revision 5 — Presentation, consistency and assignment compliance (10 December 2026)

Results build unchanged: `e03ec86e02a3` (6 November 2026). No model, setting, dataset or
result was changed; `run_pipeline.py`, `healthwise_core.py`, `app.py`, `models/`, `data/` and
`results/results.json` are byte-for-byte the Revision 4 files. Only the documents, the two QA
scripts (`validate_submission.py`, `consistency_check.py`) and the
notebook's text were revised, and the notebook was re-executed.

| # | Change | Why | Files |
|---|---|---|---|
| 1 | Model B — Restricted Model made the primary recommendation everywhere, with Model A — Full Analytical Model shown immediately after it as the analytical comparison | The report cover led with Model A while the brief recommended Model B | Report cover, §1, §12.4, §20.2, §21.4, §23; executive brief; model card; README; notebook summary and conclusion |
| 2 | The trade-off stated plainly: Model A is marginally more accurate ($1,788 vs $1,794 MAE; +0.32%, 95% CI −0.41% to +1.08%); Model B is preferred for its narrower inputs, not for demonstrated fairness — its subgroup results match Model A's | Earlier wording described the two models' accuracy as identical, which overstated Model B | Same as above |
| 3 | §12.4 table shows both models side by side; the §21.4 comparison table puts Model B first | Model B's full results were not tabulated in §12.4 | Report |
| 4 | Board memo rewritten to 229 words (brief: 150–250), identical in the notebook and the report; the report build asserts the word count | The memo was about 480 words | Notebook Part D; report §20.2 |
| 5 | Notebook renamed `HealthWise_SparshSaraya_AM26DXB016.ipynb` | The brief requires `HealthWise_<YourName>_<RollNo>.ipynb` | Notebook; README; report §25; `validate_submission.py`; `consistency_check.py` |
| 6 | Task E3 labelled honestly: the five customers are stand-in profiles, not the instructor's file, which had not been issued; the loader message no longer says "Loaded instructor file" | The notebook described the project's own file as the instructor's | Notebook E3; README; report §2 |
| 7 | Bonus 2 now opens with a three-sentence answer | The brief asks for three sentences | Notebook Bonus 2 |
| 8 | `FINAL_ASSIGNMENT_COMPLIANCE.md`: 61 requirements from the original brief checked line by line | Phase 4 of the refinement brief | New file; report §2 points to it |
| 9 | Document dates set to the revision date (10 December 2026), with the results build date shown separately | Report, brief and model card must agree | Report, brief, model card, README, notebook memo |
| 10 | Executive-summary figures for the governing risk and the sex-error comparison now come from Model B and from the same 10-repetition analysis the brief and model card use | Two slightly different aggregations (8.6% vs 8.7%) appeared in different documents | Report §1 |
| 11 | The reproducibility check now reports floats that differ only by rounding instead of hiding them under a tolerance: in this rebuild 587 values differ, by at most 1.7 × 10⁻⁹ relative (different machine); none differs beyond 10⁻⁶. A stricter 10⁻⁹ cut-off, used before, flagged one of them | The check must say exactly what differs | `validate_submission.py`; `results/validation_report.md` |
| 12 | `consistency_check.py` also checks that each document names the recommended Model B and never claims accuracy parity with Model A | Guard against the inconsistency this revision fixed | `consistency_check.py` |

---

## Revision 4 — Hardening (6 November 2026, build `e03ec86e02a3`)

No model, setting or headline figure changed: the deployed engine, pricing mode and every
Revision 3 result are reproduced exactly. This revision adds evidence and fixes documentation.

| # | Change | Why | Files | Verification |
|---|---|---|---|---|
| 1 | Tier-error anatomy: persistence of each customer's errors across the 10 repetitions; random forest and gradient boosting on the same 50 folds; a dedicated error detector; cost-versus-tier check | The referral rule catches few errors: test whether better modelling could, before accepting it | `run_pipeline.py` §14, notebook V5, report §22, brief, model card, README | 80 customers (6.7%) wrong in ≥ 9/10 reps carry 53% of all absolute error; RF gets 1% of them right, boosting 5%; detector AUC 0.51–0.52 → a data limitation, not a modelling one |
| 2 | Clean-environment test: fresh Python 3.13 virtual environment, pinned requirements, pytest, `streamlit run`, all eight tabs opened in headless Chromium | AppTest does not prove the requirements install or that the app serves in a browser; reproduces the GitHub Actions steps locally | `validate_submission.py --clean-install` | Validation report, "Clean install and browser test" |
| 3 | Cross-document consistency check | Superseded single-split figures could survive unqualified in one document | `consistency_check.py`, `validate_submission.py` | Fixed two unqualified uses (notebook C3, report §13); check now passes |
| 4 | References verified against publishers' records; WHO entry given its source (Technical Report Series 894, 2000); Varma and Simon, Hastie et al. and Cohen now cited where used | Every listed source must be real, correct and cited | `build_report.py` | Bates et al. 2024 (JASA 119(546) 1434–1445), Barber et al. 2021 (Ann. Statist. 49(1) 486–507), Frank and Hall 2001 (145–156), Lundberg and Lee 2017 (4765–4774), Mitchell et al. 2019 (220–229) checked |

---

## Revision 3 — Final validation and refinement (6 November 2026, build `24d9b7efe06d`)

Carried out against the "Master Final Refinement" brief. The pre-change audit is in
`results/audit_report.md`; every check below is evidenced in
`results/validation_report.md`. Numbers come from `results/results.json`.

**The headline changed.** The previous revision reported $6,167 → $1,535 (−75.1%) on one
80/20 split. Under 10 × 5 repeated nested cross-validation the reduction is **71.1%
(95% CI 67.6–74.4%)** for Model A and **71.0% (67.4–74.3%)** for Model B, now the
recommended model. The single split is kept as a supplementary result.

| # | Change | Why | Files | Verification |
|---|---|---|---|---|
| 1 | One `TwoStageEngine` class used by pipeline, notebook, app and tests | Three separate implementations could drift | `healthwise_core.py`, `run_pipeline.py`, `app.py`, notebook | Notebook Section V asserts equality with `results.json` |
| 2 | Encoders fixed to the valid category domain and cloned per pipeline | A shared encoder was refitted by every tier model; a tier subset without smokers crashed | `healthwise_core.py` | All 50 folds run; pytest |
| 3 | 10 × 5 repeated nested CV with shared folds for both models; customer-level bootstrap CI; repetition statistics | One split is one draw; folds are not independent | `healthwise_core.py` §10, `run_pipeline.py` §8 | `repeated_cv_results.csv`, figure 24 |
| 4 | $1,535 vs $1,908 reconciled | The single split held fewer misclassifications than usual (at or below 10% of fold MAEs; corr. 0.79) | `run_pipeline.py`, report §12.4 | `oof_discrepancy` |
| 5 | Leaf size tuned in every fold with a monotonicity gate (depth 4, min leaf 20) | Premium fell as BMI rose for 17% of tested profiles (max $38,708) | `healthwise_core.py`, `run_pipeline.py` §12 | 0 violations on the tested grid; figure 26 |
| 6 | Probability-weighted pricing (raw and Platt-calibrated, calibration inside training folds) tested | Brief asked whether it beats hard routing | `healthwise_core.py`, `run_pipeline.py` §9 | Worse by $360–367 MAE in 10/10 reps → hard routing retained; figure 25 |
| 7 | Tier-conditional conformal 80% prediction interval | Quotes had no uncertainty statement | `healthwise_core.py`, `app.py` | 80.5% coverage; 78.7–81.7% across groups; figure 27 |
| 8 | Sex-error analysis with counts, denominators, per-rep persistence, Fisher and adjusted tests | Earlier wording rested on 13 errors in one split | `run_pipeline.py` §11, report §21.2 | 7.5% vs 6.3%, p = 0.49; figure 28 |
| 9 | Model A vs B on identical folds with a pre-stated rule | B should be preferred only on evidence | `run_pipeline.py` §10 | +0.32% MAE (CI −0.41 to +1.08) → B recommended |
| 10 | Explanations from exact additive attributions of the pricing model; rule-based indicators labelled separately | Rule text was presented like model reasoning | `healthwise_core.py`, `app.py` | 1,200/1,200 valid, 0 contradictions |
| 11 | Referral threshold re-selected by a pre-stated rule (reps 1–5) and evaluated on reps 6–10 → 85% | After leaf tuning an 80% cut referred almost nobody | `run_pipeline.py` §14, `app.py` | Refers 10.7%; catches 17% of errors (AUC 0.58) |
| 12 | Field-lineage data dictionary (43 fields) replaces static dictionary; schemas recorded | Conflicting 25 / 27 / 32 column counts | `healthwise_core.py` §9, `run_pipeline.py` §17 | "Dataset schema" check |
| 13 | `date_of_birth` removed from all exports | Not needed downstream; personal data | `run_pipeline.py`, notebook | Export column check |
| 14 | Blanket warning suppression removed; underlying warnings fixed | Hid real problems | `run_pipeline.py`, `make_figures.py` | Clean pipeline log |
| 15 | 24 pytest tests; GitHub Actions workflow | No automated tests | `tests/`, `.github/workflows/tests.yml` | pytest passes locally; CI not yet run |
| 16 | Dashboard: interval, model attributions, profile indicators, input validation and extrapolation warning, build ID, prototype disclaimer, Borderline preset showing the referral path | Brief Phase 14; design preserved | `app.py` | 7 AppTest scenarios, 0 exceptions |
| 17 | Executive brief (2 pp) and model card (1 p) | New deliverables | `build_brief_and_card.py`, `reports/` | Page count and build ID checked |
| 18 | Report regenerated (new §15–17, revised §11–12, §18–25, references) | Synchronise with the new evidence | `build_report.py` | Report contains build ID and headline |
| 19 | Notebook Section V added; narratives restated; executed top to bottom | Notebook must match the pipeline | notebook | 66 code cells, 0 errors |
| 20 | `validate_submission.py` and 20-row validation matrix | No end-to-end QA record | `validate_submission.py` | `results/validation_report.md` |
| 21 | `DEPLOYMENT.md` | Deployment not possible from the build environment | — | Status Pending; no URL quoted |

---

## Revision 2 — Final technical revision (5 November 2026)

Kept for the record. Numbers below come from that revision's build and are
superseded by Revision 3 where they differ (in particular the single-split headline).

At the time the headline did not change: on 240 held-out customers the flat model
misprices by **$6,167** and the two-stage engine by **$1,535** (−75.1%), R² 0.715 → 0.919.

---

### 1. Explanation contradicted the predicted tier (e.g. HW1182)

| | |
|---|---|
| **Issue** | 91 customers' premiums were priced on the *predicted* tier but their explanation sentence described the *observed* tier. HW1182 (observed Medium, predicted High) received a High-tier premium of $69,752 with a Medium-tier explanation. |
| **Why it was wrong** | The explanation must justify the number it sits beside. The observed tier does not exist at quote time, so it cannot be the reason for a quote. |
| **Modification** | `explain_premium()` now takes `tier_field="predicted_tier"`; the pipeline and notebook both call it with the predicted tier. The enriched export carries both `risk_tier` (observed) and `oof_predicted_tier`, plus `tier_agreement`. |
| **Files** | `healthwise_core.py`, `run_pipeline.py`, notebook cell for S3, `app.py` (policy detail shows observed and predicted tier side by side and warns when they differ) |
| **Verification** | Automated check over all 1,200 explanations: 0 name a tier other than the predicted one (`explanation_validation.contradictory_tier_references = 0`). Validation check "Individual explanations" PASS. |

### 2. Stage-1 model selection leaked the test set

| | |
|---|---|
| **Issue** | `cross_val_score` ran over all 1,200 rows, so the CV score used to choose the classifier included the 240 test rows; the candidate table also showed test accuracy for every model. |
| **Why it was wrong** | Selection must not see the data used to report final performance, or the reported figure is optimistic. |
| **Modification** | CV now runs on the 960-row training partition only, inside sklearn Pipelines so preprocessing is refitted per fold. Test accuracy is reported once, for the chosen model. Added nested CV (outer 5 × inner 4) to check the depth choice itself. |
| **Files** | `run_pipeline.py` §5, notebook B1/B2/B3 (code + reflections), report §11, §13 |
| **Verification** | Depth-4 tree CV 0.9167 ± 0.0228; nested CV 0.9167 ± 0.0228 with depth 4 picked in all five outer folds. Pipeline check asserts train/test indices are disjoint and no selection row contains a test metric. |

### 3. Ridge/Lasso alpha chosen by test R²

| | |
|---|---|
| **Issue** | Alpha was picked as `argmax(test R²)`. |
| **Why it was wrong** | That is hyperparameter tuning on the held-out set. |
| **Modification** | Alpha chosen by 5-fold CV inside each tier's training rows (and the global training partition); every candidate's CV mean and sd are recorded; test scored once with the chosen alpha. |
| **Files** | `run_pipeline.py` §6, notebook C4 (cell rewritten) and C5 (gains table now computed, not typed), report §12.5, §20 |
| **Verification** | Pipeline check confirms every selected alpha is the CV argmax (global + 3 tiers). Tuned regularisation changes test R² by −0.0043 to +0.0006 versus OLS in the notebook — reported honestly, including the negative changes. |

### 4. Three conflicting cross-validated R² figures

| | |
|---|---|
| **Issue** | 0.6954 (old pipeline), 0.6817 (old notebook) and later figures coexisted without explanation. |
| **Why it was wrong** | Both old figures cross-validated over all rows, including test rows, and neither was labelled with its procedure. |
| **Modification** | `cv_registry` in results.json names each experiment. Pipeline (stratified split, train only): **0.6866 ± 0.0311** — authoritative. Notebook (plain split, train only): **0.6975 ± 0.0125** — reproduced by the pipeline. The two old figures are withdrawn. |
| **Files** | `run_pipeline.py`, notebook C1 reflection, report §12.1 |
| **Verification** | Pipeline independently reproduces the notebook's 0.6975. |

### 5. Age from date of birth

| | |
|---|---|
| **Issue** | Age was recomputed as `2026 − birth year` and claimed to match "exactly with zero disagreements". |
| **Why it was wrong** | Year subtraction ignores whether the birthday has passed. The match only shows the stored column was made the same way. |
| **Modification** | Exact age computed on a fixed reference date (`REFERENCE_DATE = 2026-06-30`). Stored age kept as the model feature (it is what the assignment supplies); `age_from_dob` and `age_dob_diff` exported as audit columns. |
| **Files** | `healthwise_core.py`, `run_pipeline.py`, notebook A6 (code shows both conventions; reflection rewritten), report §6.2 |
| **Verification** | 618 exact matches, 582 differ by exactly +1 year; year-difference age matches 1,200/1,200. |

### 6. Column-count discrepancy (25 / 27 / 32) and incomplete data dictionary

| | |
|---|---|
| **Issue** | Documents quoted different column counts; the dictionary did not match the export. |
| **Why it was wrong** | The counts referred to different stages or versions and were typed by hand. |
| **Modification** | `schemas` in results.json records all five stages (raw 17, cleaned 17, engineered 28, modelling 11, enriched 34). `data/data_dictionary.csv` is generated from the export. The notebook's own 25-column export now has its own generated dictionary in `notebook_outputs/`. |
| **Files** | `run_pipeline.py` §15, notebook final export cell, report §5 |
| **Verification** | Check "Schema consistency" PASS: dictionary 34 rows == export 34 columns. Notebook asserts the same for its export. |

### 7. Duplicate, divergent implementations

| | |
|---|---|
| **Issue** | Health Score, premium and explanation logic existed separately in the notebook, the old `run_analysis.py` and `app.py`. |
| **Why it was wrong** | Copies drift; a fix in one place did not reach the others. |
| **Modification** | `healthwise_core.py` is the single library; `run_pipeline.py` replaces `run_analysis.py`; `app.py` engine functions are thin adapters over the core. Notebook S-section imports the core and asserts the weights match. |
| **Files** | `healthwise_core.py`, `run_pipeline.py`, `app.py`, notebook |
| **Verification** | Clean rebuild in an empty folder reproduces every metric in results.json exactly and the enriched CSV byte-for-byte in content. |

### 8. OOF vs deployment predictions were not distinguished

| | |
|---|---|
| **Issue** | One `predicted_*` column set, without saying whether values were out-of-fold or from the model fitted on everything. |
| **Modification** | Export names them `oof_*` (cross-fitted, honest) and `deployment_*` (saved engine, in-sample for these rows). Portfolio statistics use OOF. |
| **Files** | `run_pipeline.py` §8–11, `app.py`, report §15.3 |
| **Verification** | OOF tier accuracy 0.9242 (< 1, as it must be); OOF and deployment tiers agree for 98.8% of customers. |

### 9. Model A vs restricted Model B

| | |
|---|---|
| **Issue** | Sex and region were "recommended for exclusion" but no model without them existed. |
| **Modification** | Model B (age, bmi, children, exercise_freq, smoker) trained and saved alongside Model A; the dashboard has a sidebar switch and labels the active model on every quote. |
| **Files** | `healthwise_core.py`, `run_pipeline.py` §10, `models/healthwise_model_restricted.joblib`, `app.py`, report §18.3 |
| **Verification** | Two-stage test MAE A $1,535 vs B $1,567 (+2.1%); classifier unchanged (its tree never splits on sex/region). AppTest run with Model B: 0 exceptions. |

### 10. Unsupported fairness and legal claims

| | |
|---|---|
| **Issue** | "Gender-based pricing is prohibited outright in several jurisdictions"; "no group is systematically mispriced". |
| **Why it was wrong** | No jurisdiction is stated in the data; and on the 240-row test set women's relative error (9.8%) was about twice men's (4.5%), which the claim ignored. |
| **Modification** | Legal statement replaced with a specific, cited example (CJEU *Test-Achats*, C-236/09) and an explicit "no compliance claim" caveat. Test-set sex gap decomposed: 11 of 13 misclassifications fell on women (Fisher p = 0.019) but out-of-fold across 1,200 customers they split 49 vs 42 (p = 0.45). Reported as a split-specific finding to monitor. |
| **Files** | `run_pipeline.py` §7 and §12, notebook S4, report §18 |
| **Verification** | Figures computed in the pipeline (`test_error_by_sex`), not typed. |

### 11. Health Score circularity and sensitivity

| | |
|---|---|
| **Issue** | Weights are derived from `annual_charge`; this was not discussed as a limitation, and sensitivity to the weighting was not tested. |
| **Modification** | Pipeline asserts `health_score` is absent from the modelling frame. Three weighting schemes compared (derived, equal, judgement-based). |
| **Files** | `run_pipeline.py` §2, report §7.3–7.4 |
| **Verification** | Customer ranking robust (rank agreement 0.948–0.974 with the primary scheme); band labels not robust (41% change band under equal weights) — reported as such. |

### 12. Premium basis

| | |
|---|---|
| **Modification** | Primary basis stated as cost markup (×1.23); gross-up (÷0.77, +5.6%) stored as `oof_premium_grossup_scenario` and reported as a sensitivity. All premiums labelled academic estimates (USD, 2 dp). |
| **Files** | `healthwise_core.py`, `run_pipeline.py`, report §15 |
| **Verification** | Check "Premium calculations" PASS: 1,200/1,200 finite, positive, equal to cost × 1.23 within rounding. |

### 13. Dashboard

| Change | File | Verification |
|---|---|---|
| Dark-mode select/multiselect controls kept a light background; fixed with structural CSS selectors | `hw_theme.py` | Live screenshot `figures/23_dashboard_calculator_dark.png` |
| Model A/B switch; observed vs predicted tier in policy detail; Stage-2 table uses train-only CV | `app.py` | AppTest: light, dark, Model B, dark + Model B, borderline referral — 0 exceptions each |
| Reads files from `models/`, `data/`, `results/` (falls back to flat layout for Streamlit Cloud) | `app.py` | AppTest run from the final folder |
| Grammar of generated explanations ("they is a smoker" → "this customer is a smoker") | `healthwise_core.py` | All 1,200 regenerated |
| Engine label "3 GLMs" → "3 linear models" (they are OLS) | `app.py` | Screenshot |

### 14. Reproducibility

| Change | File |
|---|---|
| One build script for every artefact; single seed (42); split made once | `run_pipeline.py` |
| `build_manifest.json` with library versions, split, CV schemes, selected hyperparameters and SHA-256 hashes | `results/build_manifest.json` |
| 14 validation checks, each computed from the build (none hard-coded) | `results/validation_report.md` |
| Dependencies pinned to the tested versions; pipeline packages (scipy, statsmodels, matplotlib, seaborn) added | `requirements.txt`, `requirements-dev.txt` |
| Notebook writes its own Task E1/E3 artefacts to `notebook_outputs/` so it cannot overwrite the authoritative models | notebook |
| Report generated only from pipeline outputs; dated 5 November 2026 | `build_report.py` |

### Not changed, and why

- **Stored `age` remains the model feature.** It is the variable supplied by the assignment; the convention is documented and audited instead of silently rewritten.
- **The dashboard's data tables stay light in dark mode.** Streamlit draws them on a canvas the theme CSS cannot reach. Setting `base="dark"` in `.streamlit/config.toml` would fix it but would force dark mode for every user.
- **Notebook per-tier numbers differ from the report's.** The notebook follows the lab template (each tier split separately); the pipeline uses one global stratified split. Both are explained side by side; neither was tuned on its test rows.
