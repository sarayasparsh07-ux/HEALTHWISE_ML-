# Deploying the HealthWise console to Streamlit Community Cloud

**Status: pending.** The app is deployment-ready and has been tested from a fresh
copy of this folder, but it has **not** been deployed: no Streamlit Community
Cloud account was available from the environment that built it. No live URL
exists yet, and none is quoted anywhere in the submission.

## Before deploying: data check

`data/healthwise_enriched.csv` holds 1,200 records of health attributes (BMI,
smoking status, age, sex, region) and medical charges under pseudonymous IDs
(`HW####`). The course brief does not say whether the dataset is synthetic or
whether it may be published. Until the instructor confirms that it may be made
public:

- deploy from a **private** GitHub repository, and
- in the app's sharing settings on Streamlit Community Cloud, limit viewing to
  invited accounts (for example the instructor's email address).

`date_of_birth` is already excluded from every exported file. The repository
contains no secrets, credentials or API keys.

## Steps

1. Create a GitHub repository (private, see above) and push the contents of
   this folder. `app.py` and `requirements.txt` must be at the repository root.
   Commit `models/`, `data/` and `results/`. The app reads only
   `models/*.joblib`, `models/model_metadata.json`,
   `data/healthwise_enriched.csv` and the two JSON files in `results/`.
2. Sign in at share.streamlit.io with the GitHub account and choose
   **Create app → Deploy a public app from GitHub** (or the private-app option).
3. Repository: the new repo · Branch: `main` · Main file path: `app.py`.
4. Under **Advanced settings**, choose Python 3.13 so the versions pinned in
   `requirements.txt` install as tested.
5. Deploy. The first build installs the pinned requirements (a few minutes).
6. Once it is running, check every one of the eight tabs, switch between
   Model A and Model B in the sidebar, toggle dark mode, and use the Borderline
   case preset in the Quote calculator, which should show the referral warning.
7. Record the URL only after those checks pass. Then rerun
   `python validate_submission.py --deployed-url <URL> --reference <rebuild results.json>`
   so the validation report shows the deployment as Live.

## If the build fails

- `ModuleNotFoundError`: confirm `requirements.txt` is at the repository root.
- Errors unpickling the models usually mean a different scikit-learn version.
  Keep the pins, or rebuild the models with `python run_pipeline.py` under the
  versions that are installed.
