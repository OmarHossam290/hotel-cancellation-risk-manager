"""Model pipelines. One shared preprocessing recipe for every algorithm, so the comparison is fair."""
import numpy as np
from scipy.stats import loguniform, randint  # noqa: F401  (used by tuning script)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C
from .features import BookingFeatureEngineer, Winsorizer, feature_groups

MODEL_NAMES = ["logistic_regression", "random_forest", "hist_gradient_boosting"]
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression (linear)",
    "random_forest": "Random Forest (bagging)",
    "hist_gradient_boosting": "HistGradientBoosting (boosting)",
}

# Search spaces used by scripts/04_tune.py (training data only).
TUNE_SPACES = {
    "logistic_regression": {"model__C": loguniform(1e-3, 1e1)},
    "random_forest": {
        "model__max_depth": [8, 12, 16, 24, None],
        "model__min_samples_leaf": [1, 5, 10, 20, 50],
        "model__max_features": ["sqrt", 0.3, 0.5],
    },
    "hist_gradient_boosting": {
        "model__learning_rate": loguniform(0.05, 0.3),
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100, 200],
        "model__l2_regularization": loguniform(1e-3, 10),
        "model__max_iter": [100, 200, 300],
    },
}


def make_preprocessor(add_engineered: bool = True) -> ColumnTransformer:
    skew, other, cat = feature_groups(add_engineered)
    skew_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("winsor", Winsorizer()),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    other_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("winsor", Winsorizer()),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # Categories rarer than 0.5% of training rows are grouped into one 'infrequent' bucket.
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                              sparse_output=False)),
    ])
    return ColumnTransformer(
        [("skew", skew_pipe, skew), ("num", other_pipe, other), ("cat", cat_pipe, cat)],
        remainder="drop", verbose_feature_names_out=False,
    )


def make_estimator(name: str):
    if name == "logistic_regression":
        return LogisticRegression(class_weight="balanced", max_iter=3000, random_state=C.RANDOM_STATE)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=C.RANDOM_STATE)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                              early_stopping=False, random_state=C.RANDOM_STATE)
    raise ValueError(f"unknown model: {name}")


def build_pipeline(name: str, add_engineered: bool = True, params: dict | None = None) -> Pipeline:
    pipe = Pipeline([
        ("features", BookingFeatureEngineer(add_engineered=add_engineered)),
        ("preprocess", make_preprocessor(add_engineered)),
        ("model", make_estimator(name)),
    ])
    if params:
        pipe.set_params(**{f"model__{k.removeprefix('model__')}": v for k, v in params.items()})
    return pipe
