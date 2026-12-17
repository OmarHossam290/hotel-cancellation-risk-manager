import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src import config as C  # noqa: E402
from src.data import load_train_test  # noqa: E402
from src.features import BookingFeatureEngineer, Winsorizer  # noqa: E402
from src.pipeline import MODEL_NAMES, build_pipeline  # noqa: E402
from src.schema import load_schema  # noqa: E402


@pytest.fixture(scope="module")
def small_train():
    X_tr, y_tr, X_te, y_te = load_train_test()
    return X_tr.sample(3000, random_state=0), y_tr.loc[X_tr.sample(3000, random_state=0).index], X_te, y_te


def test_no_leakage_columns_in_features(small_train):
    X, _, _, _ = small_train
    fe = BookingFeatureEngineer().fit_transform(X)
    for col in C.LEAKAGE_COLS:
        assert col not in fe.columns
        assert col not in X.columns


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_fits_and_outputs_probabilities(small_train, name):
    X, y, Xte, _ = small_train
    pipe = build_pipeline(name).fit(X, y)
    p = pipe.predict_proba(Xte.head(500))[:, 1]
    assert p.shape == (500,)
    assert np.all((p >= 0) & (p <= 1))


def test_unseen_country_does_not_crash(small_train):
    X, y, Xte, _ = small_train
    pipe = build_pipeline("logistic_regression").fit(X, y)
    row = Xte.head(1).copy()
    row["country"] = "ZZZ"
    p = pipe.predict_proba(row)[:, 1]
    assert np.isfinite(p).all()


def test_winsorizer_learns_only_from_fit_data():
    train = np.arange(1000, dtype=float).reshape(-1, 1)
    w = Winsorizer(lower=0.0, upper=0.9).fit(train)
    assert w.hi_[0] == pytest.approx(np.nanquantile(train, 0.9))
    out = w.transform(np.array([[5000.0], [-3.0], [10.0]]))
    assert out.max() <= w.hi_[0] + 1e-9
    assert out.min() >= w.lo_[0] - 1e-9


def test_feature_engineering_values():
    df = pd.DataFrame([{"hotel": "City Hotel", "arrival_date_month": "July", "arrival_date_year": 2016,
                        "arrival_date_day_of_month": 4, "adults": 2, "children": 1, "babies": 0,
                        "stays_in_weekend_nights": 2, "stays_in_week_nights": 2, "adr": 120.0}])
    out = BookingFeatureEngineer().fit_transform(df)
    assert "total_guests" not in out.columns
    assert "total_nights" not in out.columns
    assert out.loc[0, "weekend_night_share"] == pytest.approx(0.5)
    assert out.loc[0, "is_family"] == 1
    assert out.loc[0, "adr_per_guest"] == pytest.approx(40.0)
    assert out.loc[0, "arrival_month_num"] == 7


def test_saved_risk_model_loads_and_predicts():
    model = joblib.load(C.MODELS_DIR / "risk_model.joblib")
    schema = load_schema()
    sample = pd.read_csv(C.ROOT / "data" / "sample_batch.csv")
    p = model.calibrated_probability(sample[model.feature_columns])
    assert len(p) == len(sample)
    assert np.all((p >= 0) & (p <= 1))
    assert set(np.unique(model.predict(sample[model.feature_columns]))) <= {0, 1}


def test_app_schema_matches_trained_feature_columns():
    model = joblib.load(C.MODELS_DIR / "risk_model.joblib")
    schema = load_schema()
    assert list(model.feature_columns) == schema["feature_columns"]
