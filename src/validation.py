"""Time-aware cross-validation helpers. Only training data is ever used here."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit

from . import config as C

SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
    "accuracy": "accuracy",
}


def cv_scores(pipe, X, y, n_splits: int = C.N_CV_SPLITS):
    """Expanding-window CV (train on past folds, validate on the next). Returns mean/std per metric."""
    import time
    from sklearn.base import clone
    from sklearn.metrics import get_scorer

    cv = TimeSeriesSplit(n_splits=n_splits)
    per_fold = {k: [] for k in list(SCORING) + ["fit_seconds", "predict_seconds", "n_train_last_fold"]}
    scorers = {k: get_scorer(v) for k, v in SCORING.items()}
    for tr_idx, va_idx in cv.split(X):
        model = clone(pipe)
        t0 = time.perf_counter()
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        t1 = time.perf_counter()
        for k, scorer in scorers.items():
            per_fold[k].append(float(scorer(model, X.iloc[va_idx], y.iloc[va_idx])))
        t2 = time.perf_counter()
        per_fold["fit_seconds"].append(t1 - t0)
        per_fold["predict_seconds"].append(t2 - t1)
        per_fold["n_train_last_fold"].append(int(len(tr_idx)))
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": [round(x, 4) for x in v]}
            for k, v in per_fold.items()}


def metric_dict(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
    }
