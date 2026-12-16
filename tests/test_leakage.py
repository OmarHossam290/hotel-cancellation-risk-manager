import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.data import arrival_dates, clean, drop_non_features, load_raw, load_train_test, time_split  # noqa: E402


def test_outcome_and_id_columns_are_not_model_inputs():
    _, _, X_te, _ = load_train_test()
    model = joblib.load(C.MODELS_DIR / "risk_model.joblib")
    forbidden = C.LEAKAGE_COLS + C.ID_COLS + C.CHECKIN_ONLY_COLS + [C.TARGET]
    for col in forbidden:
        assert col not in model.feature_columns
        assert col not in X_te.columns


def test_test_period_strictly_after_training_period():
    X_tr, _, X_te, _ = load_train_test()
    assert arrival_dates(X_tr).max() < arrival_dates(X_te).min()


def test_no_identical_booking_rows_across_split():
    df, _ = clean(load_raw())
    feat = drop_non_features(df)
    tr, te, _ = time_split(feat)
    merged = te.merge(tr.drop_duplicates(), on=list(feat.columns), how="inner")
    assert len(merged) == 0


def test_saved_audit_all_checks_passed():
    import json
    audit = json.loads((C.METRICS_DIR / "leakage_audit.json").read_text())
    assert audit["all_passed"] is True
