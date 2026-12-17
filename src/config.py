"""Central configuration: paths, column groups and experiment constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "hotel_bookings.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

RANDOM_STATE = 42
TARGET = "is_canceled"
TEST_FRACTION = 0.20      # latest 20% of arrivals (by date) = untouched test set
N_CV_SPLITS = 5           # TimeSeriesSplit folds inside the training period

# Columns that reveal the outcome (reservation_status == Canceled/No-Show/Check-Out).
LEAKAGE_COLS = ["reservation_status", "reservation_status_date", "required_car_parking_spaces"]
REDUNDANT_COLS = ["arrival_date_week_number"]
# Identifier-like columns. Replaced by the has_agent / has_company flags.
ID_COLS = ["agent", "company"]
# Only known at check-in, so not part of a booking-time prediction.
CHECKIN_ONLY_COLS = ["assigned_room_type"]

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]
