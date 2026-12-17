import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from src.schema import load_schema, validate_booking  # noqa: E402

SCHEMA = load_schema()


def good():
    return {"hotel": "City Hotel", "lead_time": 120, "arrival_date_year": 2017, "arrival_date_month": "July",
            "arrival_date_day_of_month": 31, "stays_in_weekend_nights": 2,
            "stays_in_week_nights": 3, "adults": 2, "children": 0, "babies": 0, "meal": "BB", "country": "PRT",
            "market_segment": "Online TA", "distribution_channel": "TA/TO", "is_repeated_guest": 0,
            "previous_cancellations": 0, "previous_bookings_not_canceled": 0, "reserved_room_type": "A",
            "deposit_type": "No Deposit", "customer_type": "Transient", "adr": 110,
            "total_of_special_requests": 1, "booking_changes": 0, "days_in_waiting_list": 0, "has_agent": 1,
            "has_company": 0}


def test_valid_booking_passes():
    clean, errors, warnings = validate_booking(good(), SCHEMA)
    assert errors == []
    assert clean["adults"] == 2


def test_text_in_numeric_field_is_rejected():
    rec = good(); rec["lead_time"] = "abc"
    _, errors, _ = validate_booking(rec, SCHEMA)
    assert any("must be a number" in e for e in errors)


def test_invalid_calendar_date_is_rejected():
    rec = good(); rec["arrival_date_month"] = "February"; rec["arrival_date_day_of_month"] = 30
    _, errors, _ = validate_booking(rec, SCHEMA)
    assert any("not a valid arrival date" in e for e in errors)


def test_zero_adults_is_rejected():
    rec = good(); rec["adults"] = 0
    _, errors, _ = validate_booking(rec, SCHEMA)
    assert errors


def test_out_of_range_value_is_rejected():
    rec = good(); rec["lead_time"] = 5000
    _, errors, _ = validate_booking(rec, SCHEMA)
    assert any("between" in e for e in errors)


def test_unknown_country_is_warning_not_error():
    rec = good(); rec["country"] = "ZZZ"
    clean, errors, warnings = validate_booking(rec, SCHEMA)
    assert errors == []
    assert any("ZZZ" in w for w in warnings)


def test_missing_field_is_rejected():
    rec = good(); del rec["hotel"]
    _, errors, _ = validate_booking(rec, SCHEMA)
    assert any("required" in e for e in errors)


@pytest.mark.parametrize("field", ["country", "deposit_type", "lead_time"])
def test_blank_csv_value_is_rejected(field):
    rec = good(); rec[field] = float("nan")
    _, errors, _ = validate_booking(rec, SCHEMA)
    assert any("required" in e for e in errors)


def test_fractional_count_is_rejected():
    rec = good(); rec["adults"] = 0.6
    _, errors, _ = validate_booking(rec, SCHEMA)
    assert any("whole number" in e for e in errors)
