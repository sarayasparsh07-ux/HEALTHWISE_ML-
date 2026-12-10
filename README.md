# HealthWise Insurance — Smart Premium Engine
**Sparsh Saraya · Machine Learning (MAIB) · SP Jain School of Global Management**
Final submission (v2) · 10 December 2026 · results build `e03ec86e02a3` (6 November 2026)

## Headline result — recommended Model B (Restricted Model)

Under 10 × 5 repeated nested cross-validation (50 outer folds, every customer priced
ten times by a model that never saw them), the recommended **Model B — Restricted
Model** (age, BMI, children, exercise, smoker; no sex or region) reduces average
pricing error by **71.0% (95% CI 67.4–74.3%)** against the current flat model:
**$6,181 → $1,794** per policy, R² **0.70 → 0.89**. The ten repetitions range from
70.2% to 71.7%.

**Model A — Full Analytical Model** (adds sex and region; the model the notebook's
Parts A–E build) is the comparison: 71.1% (95% CI 67.6–74.4%), $6,198 → $1,788. It is
marginally more accurate — 0.32% lower error, a difference whose 95% CI (−0.41% to
+1.08%) includes zero. Model B is preferred because it keeps practically the same
accuracy without relying on sex or region. That does not make it fairer by itself:
its subgroup results match Model A's (report §21.4).

The earlier single-split figure ($6,167 → $1,535, 75.1%) is kept as a supplementary
result: it is at or below only 10% of the 50 fold MAEs, because that test split
happened to contain fewer tier misclassifications than usual.

Stage 1 predicts each customer's tier; the observed tier is never used to price
anyone. The oracle-tier figure ($841) is a benchmark only.

Every number in the documents, the dashboard and this README is produced by
`run_pipeline.py` from the raw file. What changed and why: **`CHANGELOG.md`**.
Line-by-line check against the lab brief: **`FINAL_ASSIGNMENT_COMPLIANCE.md`**.
What was found before changing anything: **`results/audit_report.md`**. What was
verified, and how: **`results/validation_report.md`**.

---

## What is in this folder

| Path | What it is |
|---|---|
| `HealthWise_SparshSaraya_AM26DXB016.ipynb` | The lab notebook: Tasks A1–E3, all Reflections, board memo, both bonus tasks, and Section V (repeated CV, pricing modes, monotonicity, interval coverage) which asserts its numbers equal `results.json`. Executed top to bottom in one run. |
| `run_pipeline.py` | **The authoritative build.** Cleans the data, builds the Health Score, runs repeated nested CV for both models, tests probability-weighted pricing, checks monotonicity and interval coverage, analyses errors by sex and smoker status, trains the deployed engines, writes every artefact and runs 14 validation checks. |
| `healthwise_core.py` | Shared library used by the pipeline, the notebook, the tests and the dashboard: cleaning, validation of inputs, Health Score, `TwoStageEngine` (fit, price, intervals, attributions), explanations, monotonicity grid, field lineage, repeated-CV evaluation. |
| `app.py`, `hw_theme.py`, `.streamlit/config.toml` | Eight-tab Streamlit underwriting console. |
| `tests/test_healthwise_core.py` | 24 pytest tests. `.github/workflows/tests.yml` runs them on push (not yet run: the project is not in a GitHub repository). |
| `make_figures.py`, `build_report.py`, `build_brief_and_card.py` | Regenerate `figures/`, the full report, the executive brief and the model card from the pipeline's outputs. |
| `validate_submission.py` | Runs tests, dashboard scenarios, document and notebook checks, the cross-document consistency check (`consistency_check.py`), the reproducibility comparison and, with `--clean-install`, a fresh-environment install with every dashboard tab opened in a real browser; writes `results/validation_report.md`. |
| `data/` | `healthwise.csv` (raw, unmodified), cleaned, engineered and enriched layers, `data_dictionary.csv` (field lineage), `test_customers.csv` (five stand-in unseen customers for Task E3; not the instructor's file). |
| `models/` | `healthwise_model.joblib` (Model A), `healthwise_model_restricted.joblib` (Model B, recommended), `model_metadata.json`. |
| `results/` | `results.json` (every metric), `build_manifest.json` (versions, settings, file hashes), repeated-CV tables and predictions, `individual_premium_results.csv`, `confidence_calibration.json`, `monotonicity_violations_original_config.csv`, audit and validation reports. |
| `figures/` | 24 analysis figures, the brief's headline chart (29) and 4 dashboard screenshots. |
| `reports/` | `HealthWise_Final_Report`, `HealthWise_Executive_Brief` (2 pages), `HealthWise_Model_Card` (1 page) — each as DOCX and PDF. |
| `notebook_outputs/` | The notebook's own Task E1/E3 exports, kept apart so they cannot overwrite the pipeline's models. |
| `DEPLOYMENT.md` | Streamlit Community Cloud steps and data-privacy check. **Status: pending** — no URL exists yet. |
| `FINAL_ASSIGNMENT_COMPLIANCE.md` | Every requirement of the original lab brief and its submission checklist, with the evidence for each and its status. |

## Running it

```bash
pip install -r requirements.txt          # app + pipeline (Python 3.13)
python run_pipeline.py                   # rebuilds data/, models/, results/ (about 6 minutes; HW_JOBS=4 to use more cores)
python make_figures.py                   # rebuilds figures/
streamlit run app.py                     # the console
```

For the notebook, tests and documents: `pip install -r requirements-dev.txt`, then

```bash
pytest                                                    # 24 tests
jupyter nbconvert --to notebook --execute --inplace HealthWise_SparshSaraya_AM26DXB016.ipynb
python build_report.py && python build_brief_and_card.py
cd reports && soffice --headless --convert-to pdf *.docx && cd ..
python validate_submission.py --clean-install --reference <results.json from a clean rebuild>
```

Everything uses `RANDOM_STATE = 42`. An independent rebuild in an empty folder is
compared value by value with `results.json` (row 20 of the validation report).

## How the numbers were kept honest

- **Repeated nested CV.** All tuning (tree depth and leaf size, Platt calibration,
  interval offsets) happens inside each outer training fold. Both models use the same
  50 folds. Uncertainty comes from a customer-level bootstrap on repetition-averaged
  errors; the 50 folds are not treated as independent.
- **Predicted tier only.** Stage 2 always uses Stage 1's prediction. Hard routing was
  compared with probability-weighted pricing and kept because weighting was worse
  (+$360 MAE with calibrated probabilities, worse in all 10 repetitions).
- **Monotonicity tested, not assumed.** Premiums were checked over a grid of age
  (18–64) and BMI (16–48) for 432 base profiles (Model A) and 54 (Model B, which has no
  sex or region to vary). The original configuration let the premium fall as BMI rose in
  17% of profiles, by up to $38,708, at a Stage-1 tier switch; leaf-size tuning removed
  every violation on that grid. Outside the tested range nothing is claimed.
- **Measured interval.** The "Estimated 80% prediction interval" contained the actual
  cost for 80.5% of customers out-of-fold (78.7–81.7% across tiers, sexes, smoker status
  and premium quintiles).
- **The remaining error was diagnosed, not just reported.** Random forest, gradient
  boosting and a dedicated error detector were run on the same folds to check whether the
  tier errors could be recovered from the inputs. They could not (see Known limitations).
- **Explanations match the model.** Each quote's dollar attributions are exact for the
  tier regression that priced it; rule-based "profile indicators" are labelled as such.
  0 of 1,200 explanations contradict the predicted tier.
- **Health Score is descriptive.** Its weights come from cost, so it is never a model
  input (asserted by the pipeline and a test) and is not clinically validated.

## Known limitations

- 1,200 customers of undocumented provenance, 268 in the High tier.
- About 7% of customers get the wrong tier and are mispriced by roughly 18× the usual
  error. They are almost always the same 80 customers (53% of all pricing error), whose
  recorded tier and cost do not match their inputs: a random forest gets 1% of them right,
  gradient boosting 5%, and a model trained only to find them scores AUC 0.51. The
  information that would identify them is not in the data, so the 85% referral rule
  (AUC 0.58) catches a minority and underwriter review remains necessary.
- Women's tier-misclassification rate is about one point higher than men's in every
  repetition (not significant at customer level, same in Model B); relative pricing
  error is equal. Worth monitoring.
- The stored `age` is a year-difference age, one year too high for 582 customers on
  the 2026-06-30 reference date; kept as supplied and documented.
- Premiums use an assumed 15% expense and 8% profit loading: illustrative estimates,
  not quotations.
- Task E3: the instructor's unseen-customer file had not been issued. The notebook scores
  five stand-in profiles (`data/test_customers.csv`); save the instructor's file as
  `test_customers.csv` next to the notebook and re-run the E3 cells when it arrives.
- The dashboard is not deployed and GitHub Actions has not run (see the validation
  report).
- In dark mode, Streamlit's data-table grid stays light (drawn on a canvas the theme
  cannot reach).

*An academic prototype. Findings describe associations in historical data, not causal
effects. No legal or regulatory compliance claim is made for any jurisdiction.*
