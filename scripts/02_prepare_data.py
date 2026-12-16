"""Step 02: data quality audit (before/after), outlier detection, cleaning, time-aware split."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.data import clean, drop_non_features, dump_json, load_raw, save_log, time_split  # noqa: E402


def dq_snapshot(df: pd.DataFrame) -> dict:
    num = df.select_dtypes("number")
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells_by_column": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "negative_adr": int((df["adr"] < 0).sum()),
        "zero_guest_bookings": int(((df["adults"] + df["children"].fillna(0) + df["babies"]) == 0).sum()),
        "zero_night_bookings": int(((df["stays_in_weekend_nights"] + df["stays_in_week_nights"]) == 0).sum()),
        "numeric_summary_median": num.median().round(2).to_dict(),
    }


def iqr_outliers(s: pd.Series) -> dict:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {"lower_fence": round(float(lo), 2), "upper_fence": round(float(hi), 2),
            "n_outliers": int(((s < lo) | (s > hi)).sum()),
            "share_pct": round(float(((s < lo) | (s > hi)).mean() * 100), 2),
            "max": float(s.max())}


def main():
    raw = load_raw()
    before = dq_snapshot(raw)
    clean_df, log = clean(raw)
    after = dq_snapshot(clean_df)

    outliers = {
        "before_cleaning": {c: iqr_outliers(raw[c].dropna()) for c in ["lead_time", "adr", "stays_in_week_nights"]},
        "after_cleaning": {c: iqr_outliers(clean_df[c]) for c in ["lead_time", "adr", "stays_in_week_nights"]},
    }
    # Decision on high-ADR outliers: keep them, winsorise inside the pipeline at the
    # 99.9th percentile of TRAINING data. Trees are robust; linear models get clipped + log1p.
    p999 = float(clean_df["adr"].quantile(0.999))
    outliers["adr_99_9th_percentile_all_rows"] = round(p999, 2)
    outliers["adr_rows_above_1000"] = int((clean_df["adr"] > 1000).sum())

    model_df = drop_non_features(clean_df)
    train, test, cutoff = time_split(clean_df)
    train_m, test_m = drop_non_features(train), drop_non_features(test)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(C.PROCESSED_DIR / "bookings_clean.csv", index=False)
    train_m.to_csv(C.PROCESSED_DIR / "train.csv", index=False)
    test_m.to_csv(C.PROCESSED_DIR / "test.csv", index=False)

    split_info = {
        "split_type": "time-aware (train on earlier arrivals, test on latest arrivals)",
        "cutoff_arrival_date": str(cutoff.date()),
        "train_rows": int(len(train_m)), "test_rows": int(len(test_m)),
        "train_arrival_range": [str(train["arrival_date_year"].min()), str(train["arrival_date_year"].max())],
        "train_cancel_rate": round(float(train_m[C.TARGET].mean()), 4),
        "test_cancel_rate": round(float(test_m[C.TARGET].mean()), 4),
        "dropped_non_feature_columns": sorted(set(clean_df.columns) - set(model_df.columns)),
    }
    dump_json({"before": before, "after": after, "outliers": outliers, "split": split_info},
              "data_quality_before_after.json")
    save_log(log)
    print(log.to_string())
    print("\nsplit:", split_info)
    print("\nadr p99.9 (all rows):", round(p999, 2), "| rows adr>1000:", outliers["adr_rows_above_1000"])
    print("lead_time outliers after:", outliers["after_cleaning"]["lead_time"]["n_outliers"])
    print("rows before/after:", before["rows"], after["rows"])


if __name__ == "__main__":
    main()
