# Hotel Cancellation Risk Manager

Predict whether a hotel booking will be canceled, explain each prediction with SHAP, and score bookings in a
validated Streamlit app. Built for the ML project requirements (Problem, Data & Cleaning → EDA → Preprocessing &
Models → Evaluation & XAI → Application & Deployment).

- **Full write-up:** [`REPORT.md`](REPORT.md) (objectives, EDA findings, cleaning and feature decisions, model comparison,
  error analysis, calibration, XAI, limitations)
- **Data:** [`DATA_CARD.md`](DATA_CARD.md)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

The app opens at http://localhost:8501. The trained model is already in `models/risk_model.joblib`, so no training is
needed to run it.

### Docker (bonus)
```bash
docker build -t hotel-risk .
docker run -p 8501:8501 hotel-risk
```

## Using the app
1. **Score one booking.** Fill in the form and press *Score this booking*. Invalid entries are reported
   next to the form and nothing is scored until they are fixed. Unknown countries give a warning and are still scored.
2. **Reservations risk dashboard.** Download the sample file (`data/sample_batch.csv`) or prepare your own CSV with the
   same columns, upload it, and download the scored result.
3. **About the model.** Data, validation design and limitations.

## Reproduce everything

```bash
# 1. Put hotel_bookings.csv (Kaggle "Hotel Booking Demand") in data/raw/
bash run_pipeline.sh
```

The full run takes roughly 25 minutes on a single CPU, mostly in hyperparameter search.
Steps are numbered in `scripts/`:

| Script | Purpose |
|---|---|
| `00_data_understanding.py` | Shape, types, unique counts, random records |
| `01_eda.py` | Univariate, bivariate and multivariate EDA, time-shift and quality checks |
| `02_prepare_data.py` | Data-quality audit before/after, outlier detection, cleaning, time-aware split |
| `03_baselines.py` | Default models with time-aware CV, with and without engineered features |
| `04_tune.py` | Resumable random search (time-aware CV on training data only) |
| `05_final_evaluate.py` | Model selection, calibration, threshold, one-time test evaluation, error analysis, model export |
| `06_explain.py` | SHAP global and local explanations, dependence plots, cross-check with a second model |
| `07_build_app_assets.py` | Input schema, SHAP background, sample batch for the app |
| `08_sensitivity.py` | Effect of keeping duplicates and of a random split |
| `09_leakage_audit.py` | Data-leakage audit (10 checks, evidence saved to `reports/metrics/leakage_audit.json`) |

Tests: `python -m pytest -q tests` (31 tests: cleaning, time split, leakage, pipeline, feature engineering, saved model, validation).

## Project structure

```
app/            Streamlit application
src/            config, data cleaning and splits, features, pipelines, validation, schema, risk model
scripts/        numbered pipeline steps (00 to 09)
tests/          automated tests
models/         saved model (pipeline + calibrator + threshold), input schema, SHAP background
reports/        REPORT-supporting figures (reports/figures) and metrics (reports/metrics, JSON + CSV)
data/raw/       original dataset (not committed; see DATA_CARD.md)
data/processed/ cleaned data and splits (generated)
```

## Key results (test set: arrivals from 2017-05-03)
- Selected model: tuned Logistic Regression, chosen by time-aware CV.
- ROC-AUC 0.786 (below the 0.80 target), PR-AUC 0.640, F1 0.636 at threshold 0.31.
- Expected Calibration Error 0.030.
- Main drivers: lead time, special requests, country, market segment.
- Scores are intended for the day before arrival.

## Deployment
The app is deployed at https://omar-hotel-cancellation-risk.streamlit.app. Step-by-step guide: [`DEPLOY.md`](DEPLOY.md). Options:
- **Streamlit Community Cloud:** push this repository to GitHub, choose `app/app.py` as the entry point, and make sure
  `models/` and `data/sample_batch.csv` are committed.
- **Container host:** build the Docker image above and run it on any platform that supports containers.

Live app: https://omar-hotel-cancellation-risk.streamlit.app

## Demo
- Screenshots of every main screen: `reports/app_screenshots/`
- Short walkthrough video (screenshot slideshow, no narration): `reports/demo_walkthrough.mp4`

## Suggested 3-minute demo script
1. Show the problem: front-desk risk of late cancellations (15 s).
2. Enter a long-lead, no-deposit, online-agent booking and press *Score*. Point to the risk and the band (45 s).
3. Explain the SHAP bars: point to the largest factors, such as lead time, country and special requests (45 s).
4. Enter an invalid booking (for example 30 February, or 0 adults) and show the friendly errors (20 s).
5. Open the dashboard tab, upload `data/sample_batch.csv`, and show the expected cancellations and the highest-risk list (45 s).
6. Close with the calibration result and the main limitation: time shift and per-segment over-prediction (20 s).
