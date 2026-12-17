#!/usr/bin/env bash
# Full reproduction, in order. Tuning is the slow step on a single CPU (~25 min total).
set -euo pipefail
python scripts/00_data_understanding.py
python scripts/02_prepare_data.py
python scripts/01_eda.py
for m in logistic_regression random_forest hist_gradient_boosting; do
  python scripts/03_baselines.py "$m"
  python scripts/03_baselines.py "$m" --no-engineered
done
# Tuning is resumable: each call stops at its time budget. Repeat until every model prints DONE.
python scripts/04_tune.py logistic_regression --budget 900 --n-iter 15
python scripts/04_tune.py random_forest --budget 900 --n-iter 12
python scripts/04_tune.py hist_gradient_boosting --budget 900 --n-iter 16
python scripts/05_final_evaluate.py
python scripts/06_explain.py
python scripts/07_build_app_assets.py
python scripts/08_sensitivity.py
python scripts/09_leakage_audit.py
python -m pytest -q tests
echo "Launch the app with: streamlit run app/app.py"
