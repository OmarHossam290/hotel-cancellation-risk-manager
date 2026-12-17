"""Data loading, cleaning (with an audit log) and time-aware splitting."""
import json

import pandas as pd

from . import config as C


def load_raw(path=C.RAW_DATA) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(raw: pd.DataFrame, drop_duplicates: bool = True):
    """Clean the raw bookings. Returns (clean_df, step_log_df).

    Every decision is logged so the report can show before/after evidence.
    Only deterministic, row-independent fixes happen here. Anything that learns
    statistics (winsorising, scaling, category grouping) lives in the pipeline
    and is fitted on training data only.
    """
    df = raw.copy()
    log = []

    def record(step, action, before, after, reason):
        log.append({"step": step, "action": action, "rows_before": int(before),
                    "rows_after": int(after), "reason": reason})

    n = len(df)
    if drop_duplicates:
        df = df[~df.duplicated(keep="first")]
    record("duplicates", "drop exact duplicate rows (keep first)", n, len(df),
           "No booking_id exists, so identical 32-field rows are treated as duplicates. They may include real group bookings. "
           "Sensitivity to this choice is reported in REPORT.md.")

    n = len(df)
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[guests > 0]
    record("invalid_guests", "drop bookings with 0 adults, 0 children and 0 babies", n, len(df),
           "A reservation without any guest is not a valid booking.")

    n = len(df)
    df = df[df["adults"] > 0]
    record("invalid_combination", "drop bookings with children/babies but 0 adults", n, len(df),
           "Children or babies cannot check in or book without an adult. This is an invalid combination.")

    n = len(df)
    df = df[(df["stays_in_weekend_nights"] + df["stays_in_week_nights"]) > 0]
    record("invalid_nights", "drop bookings with 0 total nights", n, len(df),
           "Zero-night stays are data-entry artifacts and cannot be priced.")

    n = len(df)
    df = df[df["adr"] >= 0]
    record("invalid_adr", "drop negative ADR", n, len(df),
           "A negative average daily rate is impossible. adr == 0 is kept (complimentary stays).")

    n_children_nan = int(df["children"].isna().sum())
    df = df.assign(children=df["children"].fillna(0).astype(int))
    record("missing_children", f"fill {n_children_nan} missing children with 0", len(df), len(df),
           "Only 4 rows are affected. Missing means no children recorded.")

    n_country_nan = int(df["country"].isna().sum())
    df = df.assign(country=df["country"].fillna("Unknown"))
    record("missing_country", f"fill {n_country_nan} missing countries with 'Unknown'", len(df), len(df),
           "Keeps the rows. 'Unknown' is a legitimate category for the model.")

    df = df.assign(has_agent=df["agent"].notna().astype(int),
                   has_company=df["company"].notna().astype(int))
    record("ids_to_flags", "replace agent/company IDs with has_agent / has_company flags", len(df), len(df),
           "Raw IDs are high-cardinality identifiers. Whether a booking used an agent or company is the signal.")

    return df.reset_index(drop=True), pd.DataFrame(log)


def drop_non_features(df: pd.DataFrame) -> pd.DataFrame:
    """Remove leakage, identifiers and check-in-only columns."""
    drop = [c for c in C.LEAKAGE_COLS + C.ID_COLS + C.CHECKIN_ONLY_COLS + C.REDUNDANT_COLS if c in df.columns]
    return df.drop(columns=drop)


def arrival_dates(df: pd.DataFrame) -> pd.Series:
    month = df["arrival_date_month"].map({m: i for i, m in enumerate(C.MONTH_NAMES, 1)})
    return pd.to_datetime(dict(year=df["arrival_date_year"], month=month,
                               day=df["arrival_date_day_of_month"]))


def time_split(df: pd.DataFrame, test_fraction: float = C.TEST_FRACTION):
    """Split by arrival date. Train on earlier arrivals, test on the latest ones.

    This mirrors deployment (predict future bookings from past data) and exposes
    the time shift that a random split would hide.
    """
    dates = arrival_dates(df)
    sorted_dates = dates.sort_values(kind="stable")
    cut_pos = int(round(len(sorted_dates) * (1 - test_fraction)))
    cutoff = sorted_dates.iloc[cut_pos]
    train = df[dates < cutoff]
    test = df[dates >= cutoff]
    return train, test, cutoff


def save_log(log: pd.DataFrame, name: str = "cleaning_log.csv"):
    C.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    log.to_csv(C.METRICS_DIR / name, index=False)
    return C.METRICS_DIR / name


def dump_json(obj, name):
    C.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.METRICS_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    return path


def load_train_test():
    """Load processed train/test splits, sorted chronologically (required by TimeSeriesSplit)."""
    tr = pd.read_csv(C.PROCESSED_DIR / "train.csv")
    te = pd.read_csv(C.PROCESSED_DIR / "test.csv")
    tr = tr.assign(_d=arrival_dates(tr)).sort_values("_d", kind="stable").drop(columns="_d").reset_index(drop=True)
    te = te.assign(_d=arrival_dates(te)).sort_values("_d", kind="stable").drop(columns="_d").reset_index(drop=True)
    return (tr.drop(columns=[C.TARGET]), tr[C.TARGET],
            te.drop(columns=[C.TARGET]), te[C.TARGET])
