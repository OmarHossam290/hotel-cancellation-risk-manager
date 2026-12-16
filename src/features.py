"""Feature engineering and feature-group definitions.

Everything in this module is either deterministic per row (no learned state,
so no leakage) or a sklearn transformer whose statistics are fitted only on
the training data inside the pipeline.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config as C

CATEGORICAL = ["hotel", "meal", "country", "market_segment", "distribution_channel",
               "reserved_room_type", "deposit_type", "customer_type"]

# Raw or simple encoded booking characteristics (known at booking time).
BASE_NUMERIC = ["lead_time", "arrival_month_num", "arrival_date_week_number",
                "arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
                "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
                "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list",
                "adr", "required_car_parking_spaces", "total_of_special_requests",
                "has_agent", "has_company"]

# Features created by BookingFeatureEngineer (ablation: can be switched off).
ENGINEERED = ["total_guests", "total_nights", "weekend_night_share", "is_family",
              "adr_per_guest", "arrival_dayofweek", "is_weekend_arrival"]

# Heavy right-skew: log1p is applied before scaling for linear models.
SKEWED = ["lead_time", "adr", "adr_per_guest", "total_nights", "total_guests",
          "days_in_waiting_list", "previous_cancellations", "previous_bookings_not_canceled",
          "booking_changes", "total_of_special_requests"]


def numeric_features(add_engineered: bool = True):
    return BASE_NUMERIC + (ENGINEERED if add_engineered else [])


def feature_groups(add_engineered: bool = True):
    num = numeric_features(add_engineered)
    skew = [c for c in SKEWED if c in num]
    other = [c for c in num if c not in skew]
    return skew, other, list(CATEGORICAL)


class BookingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds derived booking features. Stateless: fit() learns nothing."""

    def __init__(self, add_engineered=True):
        self.add_engineered = add_engineered

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        month_num = X["arrival_date_month"].map({m: i for i, m in enumerate(C.MONTH_NAMES, 1)})
        X["arrival_month_num"] = month_num
        if self.add_engineered:
            guests = (X["adults"] + X["children"] + X["babies"]).astype(float)
            nights = (X["stays_in_weekend_nights"] + X["stays_in_week_nights"]).astype(float)
            dates = pd.to_datetime(dict(year=X["arrival_date_year"], month=month_num,
                                        day=X["arrival_date_day_of_month"]))
            X["total_guests"] = guests
            X["total_nights"] = nights
            X["weekend_night_share"] = np.where(nights > 0, X["stays_in_weekend_nights"] / nights.clip(lower=1), 0.0)
            X["is_family"] = ((X["children"] + X["babies"]) > 0).astype(int)
            X["adr_per_guest"] = X["adr"] / guests.clip(lower=1)
            X["arrival_dayofweek"] = dates.dt.dayofweek
            X["is_weekend_arrival"] = (dates.dt.dayofweek >= 5).astype(int)
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clips each numeric column to training-set quantiles (learned in fit)."""

    def __init__(self, lower=0.001, upper=0.999):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        """Clipping does not rename or add columns, so names pass through unchanged."""
        return np.asarray(input_features, dtype=object)
