"""Deployable risk model: fitted pipeline + probability calibrator + decision threshold.

The app loads this single object, so raw booking input goes through exactly the same
feature engineering, preprocessing and model that were evaluated.
"""
import numpy as np
import pandas as pd


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class RiskModel:
    def __init__(self, pipeline, calibrator=None, calibration_method="none",
                 threshold=0.5, feature_columns=None, metadata=None):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.calibration_method = calibration_method
        self.threshold = float(threshold)
        self.feature_columns = list(feature_columns or [])
        self.metadata = dict(metadata or {})

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        """Uncalibrated model score (class-weighted, NOT a true probability)."""
        return self.pipeline.predict_proba(X[self.feature_columns])[:, 1]

    def _calibrate(self, raw: np.ndarray) -> np.ndarray:
        if self.calibration_method == "isotonic":
            return self.calibrator.predict(raw)
        if self.calibration_method == "platt":
            return self.calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
        return raw

    def calibrated_probability(self, X: pd.DataFrame) -> np.ndarray:
        return self._calibrate(self.raw_score(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.calibrated_probability(X) >= self.threshold).astype(int)
