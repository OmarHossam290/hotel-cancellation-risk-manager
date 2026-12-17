"""Input schema and validation for a single booking (used by the app and by tests).

Rules are split into hard errors (the booking cannot be scored) and warnings (it can be
scored, but the model is less reliable or the value is unseen in training).
"""
import calendar
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

NUMERIC_SPEC = {
    "lead_time": dict(label="Lead time (days from booking to arrival)", kind="int", min=0, max=737, default=30),
    "arrival_date_year": dict(label="Arrival year", kind="int", min=2015, max=2030, default=2017),
    "arrival_date_day_of_month": dict(label="Arrival day of month", kind="int", min=1, max=31, default=15),
    "stays_in_weekend_nights": dict(label="Weekend nights (Sat/Sun)", kind="int", min=0, max=19, default=1),
    "stays_in_week_nights": dict(label="Week nights", kind="int", min=0, max=50, default=2),
    "adults": dict(label="Adults", kind="int", min=1, max=10, default=2),
    "children": dict(label="Children", kind="int", min=0, max=10, default=0),
    "babies": dict(label="Babies", kind="int", min=0, max=10, default=0),
    "is_repeated_guest": dict(label="Repeated guest (0/1)", kind="int", min=0, max=1, default=0),
    "previous_cancellations": dict(label="Previous cancellations", kind="int", min=0, max=30, default=0),
    "previous_bookings_not_canceled": dict(label="Previous bookings not canceled", kind="int", min=0, max=80, default=0),
    "booking_changes": dict(label="Booking changes", kind="int", min=0, max=30, default=0),
    "days_in_waiting_list": dict(label="Days on waiting list", kind="int", min=0, max=400, default=0),
    "adr": dict(label="Average daily rate (price per night, EUR)", kind="float", min=0, max=5400, default=100.0),
    "total_of_special_requests": dict(label="Special requests", kind="int", min=0, max=5, default=0),
    "has_agent": dict(label="Booked through a travel agent", kind="flag", min=0, max=1, default=0),
    "has_company": dict(label="Booked on behalf of a company", kind="flag", min=0, max=1, default=0),
}
MONTH_FIELD = "arrival_date_month"
CATEGORICAL_FIELDS = ["hotel", "meal", "country", "market_segment", "distribution_channel",
                      "reserved_room_type", "deposit_type", "customer_type"]
CATEGORICAL_LABELS = {
    "hotel": "Hotel type", "meal": "Meal plan", "country": "Guest country (ISO-3)",
    "market_segment": "Market segment", "distribution_channel": "Distribution channel",
    "reserved_room_type": "Reserved room type", "deposit_type": "Deposit type",
    "customer_type": "Customer type",
}
MONTH_NAMES = C.MONTH_NAMES
SCHEMA_PATH = C.MODELS_DIR / "feature_schema.json"


def load_schema(path: Path = SCHEMA_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_blank(value):
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return bool(pd.isna(value))


def _to_number(value, kind):
    if _is_blank(value):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NOT_A_NUMBER"
    if not np.isfinite(v):
        return "NOT_A_NUMBER"
    if kind in ("int", "flag"):
        return int(v) if v.is_integer() else "NOT_AN_INTEGER"
    return v


def validate_booking(raw: dict, schema: dict):
    """Returns (clean_record, errors, warnings). Clean record is only meaningful when errors == []."""
    errors, warnings, clean = [], [], {}

    for field, spec in NUMERIC_SPEC.items():
        label = spec["label"]
        v = _to_number(raw.get(field), spec["kind"])
        if v is None:
            errors.append(f"'{label}' is required.")
            continue
        if v == "NOT_A_NUMBER":
            errors.append(f"'{label}' must be a number, got '{raw.get(field)}'.")
            continue
        if v == "NOT_AN_INTEGER":
            errors.append(f"'{label}' must be a whole number, got '{raw.get(field)}'.")
            continue
        if v < spec["min"] or v > spec["max"]:
            errors.append(f"'{label}' must be between {spec['min']} and {spec['max']} (got {v}).")
            continue
        clean[field] = v

    # Date validity (e.g. 31 February)
    month = raw.get(MONTH_FIELD)
    if month not in MONTH_NAMES:
        errors.append("'Arrival month' must be one of the 12 month names.")
    elif {"arrival_date_year", "arrival_date_day_of_month"} <= set(clean):
        y, d = clean["arrival_date_year"], clean["arrival_date_day_of_month"]
        last = calendar.monthrange(y, MONTH_NAMES.index(month) + 1)[1]
        if d > last:
            errors.append(f"{month} {y} has only {last} days, so day {d} is not a valid arrival date.")
        else:
            clean[MONTH_FIELD] = month
    if MONTH_FIELD not in clean and month in MONTH_NAMES:
        clean[MONTH_FIELD] = month

    if "adults" in clean and clean["adults"] < 1:
        errors.append("A booking needs at least one adult.")
    nights = clean.get("stays_in_weekend_nights", 0) + clean.get("stays_in_week_nights", 0)
    if {"stays_in_weekend_nights", "stays_in_week_nights"} <= set(clean) and nights == 0:
        errors.append("The stay must be at least one night.")

    if "adr" in clean and clean["adr"] > 1000:
        warnings.append("The price per night is unusually high. The model is less reliable for prices above 1,000.")

    if clean.get("arrival_date_year", 0) > 2017:
        warnings.append("The model was trained on arrivals from 2015 to 2017. Estimates for later years are less reliable.")

    cat_values = schema["categorical"]
    for field in CATEGORICAL_FIELDS:
        v = raw.get(field)
        if _is_blank(v):
            errors.append(f"'{CATEGORICAL_LABELS[field]}' is required.")
            continue
        v = str(v).strip()
        if v not in cat_values[field]["allowed"]:
            warnings.append(f"'{v}' is not a {CATEGORICAL_LABELS[field].lower()} seen in training. "
                            f"It will be scored in the 'infrequent' group.")
        clean[field] = v

    if errors:
        return None, errors, warnings

    # Make the record match the exact feature columns the pipeline was trained on (engineered inside)
    clean["arrival_date_year"] = int(clean["arrival_date_year"])
    return clean, errors, warnings


def validate_batch(df: pd.DataFrame, schema: dict):
    """Validate an uploaded CSV. Returns (valid_df, row_errors, schema_problems)."""
    required = list(NUMERIC_SPEC) + [MONTH_FIELD] + CATEGORICAL_FIELDS
    problems = []
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        problems.append(f"Missing columns: {', '.join(missing_cols)}")
    extra_cols = [c for c in df.columns if c not in required]
    if extra_cols:
        problems.append(f"Extra columns will be ignored: {', '.join(extra_cols)}")
    if missing_cols:
        return None, [], problems
    good, row_errors = [], []
    for i, rec in enumerate(df.to_dict(orient="records"), start=1):
        clean, errs, _ = validate_booking(rec, schema)
        if errs:
            row_errors.append({"row": i, "errors": errs})
        else:
            good.append(clean)
    return pd.DataFrame(good), row_errors, problems
