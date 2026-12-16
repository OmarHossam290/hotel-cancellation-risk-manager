"""Hotel Cancellation Risk Manager: Streamlit app.

Tab 1: score one booking, with validation and a per-booking explanation.
Tab 2: reservations risk dashboard for a CSV of bookings.

Run locally:  streamlit run app/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.schema import (CATEGORICAL_FIELDS, CATEGORICAL_LABELS, MONTH_FIELD, NUMERIC_SPEC,  # noqa: E402
                        load_schema, validate_batch, validate_booking)

st.set_page_config(page_title="Hotel Cancellation Risk Manager", page_icon="🏨", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_assets():
    model = joblib.load(C.MODELS_DIR / "risk_model.joblib")
    schema = load_schema()
    bg = np.load(C.MODELS_DIR / "shap_background.npz", allow_pickle=True)
    explainer = shap.LinearExplainer(model.pipeline.named_steps["model"],
                                      shap.maskers.Independent(bg["background"], max_samples=800))
    return model, schema, explainer, list(bg["names"])


def pretty(name: str) -> str:
    for a, b in [("hotel_", "hotel="), ("deposit_type_", "deposit="), ("market_segment_", "segment="),
                 ("customer_type_", "customer="), ("meal_", "meal="), ("distribution_channel_", "channel="),
                 ("reserved_room_type_", "room="), ("country_", "country=")]:
        name = name.replace(a, b)
    return name


def band(p, thr):
    if p >= thr:
        return "HIGH RISK", "#e11d48"
    if p >= thr * 0.5:
        return "WATCH", "#f59e0b"
    return "LOW RISK", "#0d9488"


def fmt_p(p):
    return "<1%" if p < 0.01 else f"{p:.0%}"


model, schema, explainer, bg_names = load_assets()

# Consistency guard: the app must use exactly the feature schema the pipeline was trained on
TRAINED_COLS = list(model.feature_columns)
if TRAINED_COLS != schema["feature_columns"]:
    st.error("Feature schema mismatch between the saved model and the app schema. Re-run scripts 05 and 07.")
    st.stop()

st.title("🏨 Hotel Cancellation Risk Manager")
st.caption(f"Model: {model.metadata.get('model', '').replace('_', ' ').title()} · calibration: {model.calibration_method} · "
           f"decision threshold: {model.threshold:.2f} · trained on bookings arriving before {schema.get('cutoff', '2017-05-03')}")

tab_one, tab_batch, tab_about = st.tabs(["Score one booking", "Reservations risk dashboard", "About the model"])

# ------------------------------------------------------------------ Tab 1
with tab_one:
    st.write("Enter the booking characteristics known at booking time. Fields are checked before scoring.")
    with st.form("booking_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Stay")
            hotel = st.selectbox(CATEGORICAL_LABELS["hotel"], schema["categorical"]["hotel"]["allowed"])
            month = st.selectbox("Arrival month", schema["months"], index=6)
            day = st.number_input("Arrival day of month", 1, 31, 15)
            year = st.number_input("Arrival year", 2015, 2030, 2017)
            week = st.number_input("Arrival ISO week number", 1, 53, 29)
            weekend = st.number_input("Weekend nights", 0, 19, 2)
            weeknights = st.number_input("Week nights", 0, 50, 3)
            lead = st.number_input("Lead time (days from booking to arrival)", 0, 737, 120)
        with c2:
            st.subheader("Guests & booking")
            adults = st.number_input("Adults", 1, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 10, 0)
            country = st.selectbox(CATEGORICAL_LABELS["country"], schema["categorical"]["country"]["allowed"],
                                   index=schema["categorical"]["country"]["allowed"].index("PRT")
                                   if "PRT" in schema["categorical"]["country"]["allowed"] else 0)
            meal = st.selectbox(CATEGORICAL_LABELS["meal"], schema["categorical"]["meal"]["allowed"])
            room = st.selectbox(CATEGORICAL_LABELS["reserved_room_type"], schema["categorical"]["reserved_room_type"]["allowed"])
            deposit = st.selectbox(CATEGORICAL_LABELS["deposit_type"], schema["categorical"]["deposit_type"]["allowed"])
            customer = st.selectbox(CATEGORICAL_LABELS["customer_type"], schema["categorical"]["customer_type"]["allowed"])
        with c3:
            st.subheader("Channel & price")
            segment = st.selectbox(CATEGORICAL_LABELS["market_segment"], schema["categorical"]["market_segment"]["allowed"])
            channel = st.selectbox(CATEGORICAL_LABELS["distribution_channel"], schema["categorical"]["distribution_channel"]["allowed"])
            adr = st.number_input("Average daily rate (EUR per night)", 0.0, 5400.0, 110.0, step=5.0)
            parking = st.number_input("Parking spaces requested", 0, 8, 0)
            requests = st.number_input("Special requests", 0, 5, 1)
            changes = st.number_input("Booking changes", 0, 30, 0)
            waiting = st.number_input("Days on waiting list", 0, 400, 0)
            prev_c = st.number_input("Previous cancellations", 0, 30, 0)
            prev_nc = st.number_input("Previous bookings not canceled", 0, 80, 0)
            repeated = st.checkbox("Repeated guest")
            agent = st.checkbox("Booked through a travel agent")
            company = st.checkbox("Booked on behalf of a company")
        submitted = st.form_submit_button("Score this booking", type="primary")

    if submitted:
        raw = {"hotel": hotel, "lead_time": lead, "arrival_date_year": year, MONTH_FIELD: month,
               "arrival_date_day_of_month": day, "arrival_date_week_number": week,
               "stays_in_weekend_nights": weekend, "stays_in_week_nights": weeknights,
               "adults": adults, "children": children, "babies": babies, "meal": meal, "country": country,
               "market_segment": segment, "distribution_channel": channel, "is_repeated_guest": int(repeated),
               "previous_cancellations": prev_c, "previous_bookings_not_canceled": prev_nc,
               "reserved_room_type": room, "deposit_type": deposit, "booking_changes": changes,
               "days_in_waiting_list": waiting, "customer_type": customer, "adr": adr,
               "required_car_parking_spaces": parking, "total_of_special_requests": requests,
               "has_agent": int(agent), "has_company": int(company)}
        clean, errors, warnings_ = validate_booking(raw, schema)
        for w in warnings_:
            st.warning(w)
        if errors:
            st.error("This booking cannot be scored yet:")
            for e in errors:
                st.write(f"- {e}")
        else:
            X = pd.DataFrame([clean])[TRAINED_COLS]
            raw_score = float(model.raw_score(X)[0])
            p = float(model.calibrated_probability(X)[0])
            label, color = band(p, model.threshold)
            k1, k2, k3 = st.columns(3)
            k1.metric("Estimated cancellation risk", fmt_p(p))
            k2.markdown(f"<div style='font-size:14px'>Risk band</div><div style='font-size:28px;font-weight:700;color:{color}'>{label}</div>",
                        unsafe_allow_html=True)
            k3.metric("Flag threshold", f"{model.threshold:.0%}")
            st.caption("Calibrated estimate from validation on later bookings. It is a decision aid, not a guarantee.")

            pre = model.pipeline[:-1]
            Z = pre.transform(X)
            sv = explainer.shap_values(Z)[0]
            base = float(np.ravel(explainer.expected_value)[0])
            contrib = pd.DataFrame({"feature": [pretty(n) for n in bg_names], "shap": sv})
            contrib = contrib.reindex(contrib.shap.abs().sort_values(ascending=False).index).head(10)
            st.subheader("Why this estimate?")
            st.write("Bars show how much each booking feature pushes the **raw model score** up (toward cancellation, red) "
                     "or down (toward keeping the booking, teal). Values are in log-odds of the raw score.")
            fig, ax = plt.subplots(figsize=(8, 4.2))
            colors = ["#e11d48" if v > 0 else "#0d9488" for v in contrib.shap[::-1]]
            ax.barh(contrib.feature[::-1], contrib.shap[::-1], color=colors)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_xlabel("contribution to log-odds (base value %.2f, raw score %.2f)" % (base, raw_score))
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.info("Explanations describe the model's behaviour. They do not prove the cause of a cancellation. "
                    "Check them against business knowledge before acting.")

# ------------------------------------------------------------------ Tab 2
with tab_batch:
    st.write("Upload a CSV of upcoming bookings to score them all. Required columns are the booking fields from the "
             "single-booking form (sample file: `data/sample_batch.csv`).")
    sample_path = ROOT / "data" / "sample_batch.csv"
    if sample_path.exists():
        st.download_button("Download sample CSV", sample_path.read_bytes(), "sample_batch.csv", "text/csv")
    upload = st.file_uploader("Bookings CSV", type=["csv"])
    if upload is not None:
        try:
            df_in = pd.read_csv(upload)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the file: {exc}")
            st.stop()
        valid, row_errors, problems = validate_batch(df_in, schema)
        for pmsg in problems:
            (st.warning if pmsg.startswith("Extra") else st.error)(pmsg)
        if valid is None:
            st.stop()
        if row_errors:
            st.warning(f"{len(row_errors)} of {len(df_in)} rows were skipped because they have errors.")
            with st.expander("Show row errors"):
                st.json(row_errors[:50])
        if len(valid) == 0:
            st.stop()
        probs = model.calibrated_probability(valid[TRAINED_COLS])
        scored = valid.assign(cancel_risk=np.round(probs, 4),
                              risk_band=[band(p, model.threshold)[0] for p in probs])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Bookings scored", f"{len(scored):,}")
        k2.metric("Expected cancellations", f"{probs.sum():,.0f}")
        k3.metric("High-risk bookings", f"{(probs >= model.threshold).sum():,}")
        k4.metric("Average risk", f"{probs.mean():.0%}")
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.hist(probs, bins=20, color="#0d9488")
            ax.axvline(model.threshold, color="#e11d48", ls="--", label="threshold")
            ax.set_title("Distribution of calibrated risk"); ax.legend()
            st.pyplot(fig); plt.close(fig)
        with c2:
            by = scored.groupby("market_segment").agg(bookings=("cancel_risk", "size"),
                                                     avg_risk=("cancel_risk", "mean")).sort_values("avg_risk")
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.barh(by.index, by.avg_risk, color="#6366f1")
            ax.set_title("Average risk by market segment"); ax.set_xlabel("average calibrated risk")
            st.pyplot(fig); plt.close(fig)
        st.subheader("Highest-risk bookings")
        cols = ["cancel_risk", "risk_band", "hotel", "arrival_date_month", "arrival_date_day_of_month",
                "lead_time", "adr", "deposit_type", "market_segment", "customer_type"]
        st.dataframe(scored.sort_values("cancel_risk", ascending=False)[cols].head(25), use_container_width=True)
        st.download_button("Download scored bookings (CSV)", scored.to_csv(index=False).encode("utf-8"),
                           "scored_bookings.csv", "text/csv")

# ------------------------------------------------------------------ Tab 3
with tab_about:
    st.markdown("""
**Question:** which bookings are likely to be canceled, so the front desk can act early (overbooking limits, deposit reminders, confirmation calls).

**Data:** Hotel Booking Demand (119,390 bookings, two Portuguese hotels, arrivals 2015 to 2017). Leakage columns (`reservation_status`, `reservation_status_date`) are removed, because they reveal the outcome.

**Validation:** the model is trained on earlier arrivals and tested on the latest 20% of arrivals (time-aware split), so the reported numbers reflect how the model would perform on future bookings.

**Limitations**
- Booking characteristics change over time (price, cancellation rates). Retraining and recalibration are needed as data changes.
- Country is a strong predictor. It can encode nationality-related patterns, so it must not be used alone to make decisions about guests.
- `booking_changes`, `special requests` and `parking` can change after booking. The model reads them as they stand when scored.
""")
