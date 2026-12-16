import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src import config as C  # noqa: E402
from src.data import arrival_dates, clean, drop_non_features, load_raw, time_split  # noqa: E402


@pytest.fixture(scope="module")
def cleaned():
    df, log = clean(load_raw())
    return df, log


def test_no_exact_duplicates_after_cleaning(cleaned):
    df, _ = cleaned
    assert not df.duplicated().any()


def test_no_bookings_without_adults_guests_or_nights(cleaned):
    df, _ = cleaned
    assert (df["adults"] > 0).all()
    assert ((df["adults"] + df["children"] + df["babies"]) > 0).all()
    assert ((df["stays_in_weekend_nights"] + df["stays_in_week_nights"]) > 0).all()


def test_no_negative_adr_and_no_missing_children(cleaned):
    df, _ = cleaned
    assert (df["adr"] >= 0).all()
    assert df["children"].notna().all()


def test_cleaning_log_is_complete(cleaned):
    _, log = cleaned
    assert {"duplicates", "invalid_guests", "invalid_combination", "invalid_nights",
            "invalid_adr"} <= set(log["step"])
    assert (log["rows_after"] <= log["rows_before"]).all()


def test_leakage_and_ids_are_removed(cleaned):
    df, _ = cleaned
    feats = drop_non_features(df)
    for col in C.LEAKAGE_COLS + C.ID_COLS + C.CHECKIN_ONLY_COLS:
        assert col not in feats.columns


def test_time_split_is_chronological(cleaned):
    df, _ = cleaned
    feats = drop_non_features(df)
    tr, te, cutoff = time_split(feats)
    d_tr = arrival_dates(tr)
    d_te = arrival_dates(te)
    assert d_tr.max() < d_te.min()
    assert len(tr) + len(te) == len(feats)
    assert 0.15 < len(te) / len(feats) < 0.25


def test_arrival_dates_are_valid(cleaned):
    df, _ = cleaned
    d = arrival_dates(df)
    assert d.notna().all()
