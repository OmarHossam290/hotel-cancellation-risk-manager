"""Step 01: Exploratory data analysis (univariate, bivariate, multivariate, quality checks)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from statsmodels.stats.outliers_influence import variance_inflation_factor  # noqa: E402
from statsmodels.tools.tools import add_constant  # noqa: E402

from src import config as C  # noqa: E402
from src.features import BookingFeatureEngineer, numeric_features  # noqa: E402
from src.data import dump_json, load_raw, clean, time_split  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
FIG = C.FIG_DIR
FIG.mkdir(parents=True, exist_ok=True)
MONTHS = C.MONTH_NAMES
SHORT_MONTH = {m: m[:3] for m in MONTHS}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=110)
    plt.close(fig)


def main():
    raw = load_raw()
    full, _ = clean(raw)
    df = time_split(full)[0].copy()
    full["arrival_month_num"] = full["arrival_date_month"].map({m: i for i, m in enumerate(MONTHS, 1)})
    df["arrival_month_num"] = df["arrival_date_month"].map({m: i for i, m in enumerate(MONTHS, 1)})
    findings = {}

    # ---------- 03.A Univariate ----------
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[C.TARGET].value_counts().sort_index()
    ax.bar(["Kept (0)", "Canceled (1)"], counts.values, color=["#0d9488", "#e11d48"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_title("Target balance (is_canceled)")
    save(fig, "01_target_balance.png")
    findings["target_balance"] = {"cancel_rate": round(float(df[C.TARGET].mean()), 4), "n": int(len(df))}

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    sns.histplot(df["lead_time"], bins=60, ax=axes[0, 0], color="#0d9488")
    axes[0, 0].set_title("lead_time (days) — right-skewed")
    sns.histplot(df.loc[df["adr"] < 400, "adr"], bins=60, ax=axes[0, 1], color="#6366f1")
    axes[0, 1].set_title("adr (price) — clipped at 400 for display")
    sns.histplot(df["total_nights"] if "total_nights" in df else df["stays_in_week_nights"] + df["stays_in_weekend_nights"],
                 bins=range(0, 30), ax=axes[1, 0], color="#f59e0b")
    axes[1, 0].set_title("Total nights per booking")
    sns.histplot(df["previous_cancellations"], bins=range(0, 15), ax=axes[1, 1], color="#e11d48")
    axes[1, 1].set_title("previous_cancellations")
    save(fig, "02_univariate_numeric_hist.png")
    skew = {c: round(float(df[c].skew()), 2) for c in ["lead_time", "adr", "stays_in_week_nights",
                                                        "previous_cancellations", "booking_changes"]}
    kurt = {c: round(float(df[c].kurt()), 2) for c in ["lead_time", "adr"]}
    findings["skewness"] = skew
    findings["kurtosis_excess"] = kurt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(y=df["lead_time"], ax=axes[0], color="#99f6e4")
    axes[0].set_title("lead_time boxplot (many IQR outliers)")
    sns.boxplot(y=df.loc[df["adr"] < 1000, "adr"], ax=axes[1], color="#c7d2fe")
    axes[1].set_title("adr boxplot (values > 1000 hidden, 1 row)")
    save(fig, "03_univariate_boxplots.png")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    cat_cols = ["hotel", "meal", "market_segment", "distribution_channel", "deposit_type", "customer_type"]
    for ax, col in zip(axes.ravel(), cat_cols):
        order = df[col].value_counts().index
        sns.countplot(data=df, y=col, order=order, ax=ax, color="#94a3b8")
        ax.set_title(f"count: {col}")
    save(fig, "04_univariate_categorical_counts.png")

    # ---------- 03.B Bivariate ----------
    num_cols = ["lead_time", "adr", "total_nights", "adults", "children", "babies",
                "booking_changes", "days_in_waiting_list", "previous_cancellations",
                "is_repeated_guest", "total_of_special_requests",
                "arrival_month_num", C.TARGET]
    df_num = df.assign(total_nights=df.stays_in_week_nights + df.stays_in_weekend_nights)
    corr = df_num[num_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Pearson correlation (numeric features and target)")
    save(fig, "05_correlation_heatmap.png")
    findings["top_correlations_with_target"] = corr[C.TARGET].drop(C.TARGET).sort_values(
        key=np.abs, ascending=False).head(8).round(3).to_dict()

    sample = df.sample(4000, random_state=C.RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.scatterplot(data=sample[sample["adr"] < 400], x="lead_time", y="adr", hue=C.TARGET,
                    palette={0: "#0d9488", 1: "#e11d48"}, alpha=0.35, s=14, ax=ax)
    ax.set_title("lead_time vs ADR (sample of 4,000; color = canceled)")
    save(fig, "06_scatter_leadtime_adr.png")

    df["lead_bucket"] = pd.cut(df["lead_time"], [-1, 7, 30, 90, 180, 365, 1000],
                               labels=["0-7d", "8-30d", "31-90d", "91-180d", "181-365d", ">365d"])
    df["adr_bucket"] = pd.qcut(df["adr"], 5, duplicates="drop").astype(str)
    lead_tbl = df.groupby("lead_bucket", observed=True)[C.TARGET].agg(["mean", "size"]).round(3)
    adr_tbl = df.groupby("adr_bucket", observed=True)[C.TARGET].agg(["mean", "size"]).round(3)
    findings["cancel_rate_by_lead_bucket"] = lead_tbl.to_dict(orient="index")
    findings["cancel_rate_by_adr_quintile"] = adr_tbl.to_dict(orient="index")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    lead_tbl["mean"].plot(kind="bar", ax=axes[0], color="#0d9488")
    axes[0].set_title("Cancellation rate by lead time bucket"); axes[0].set_ylabel("cancel rate")
    adr_tbl["mean"].plot(kind="bar", ax=axes[1], color="#6366f1")
    axes[1].set_title("Cancellation rate by ADR quintile"); axes[1].set_ylabel("cancel rate")
    axes[1].tick_params(axis="x", rotation=25)
    for a in axes:
        for p in a.patches:
            a.annotate(f"{p.get_height():.0%}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
    save(fig, "07_cancel_rate_by_leadtime_and_adr.png")

    group_tbl = {}
    for col in ["deposit_type", "customer_type", "market_segment", "hotel", "is_repeated_guest"]:
        group_tbl[col] = df.groupby(col)[C.TARGET].agg(["mean", "size"]).round(3).to_dict(orient="index")
    findings["groupby_summaries"] = group_tbl
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    df.groupby("deposit_type")[C.TARGET].mean().sort_values().plot(kind="barh", ax=axes[0], color="#f59e0b")
    axes[0].set_title("Cancel rate by deposit_type")
    df.groupby("market_segment")[C.TARGET].mean().sort_values().plot(kind="barh", ax=axes[1], color="#6366f1")
    axes[1].set_title("Cancel rate by market_segment")
    save(fig, "08_groupby_deposit_segment.png")

    # ---------- 03.C Multivariate & quality ----------
    model_numeric = BookingFeatureEngineer().fit_transform(df)[numeric_features(True)].astype(float)
    X = add_constant(model_numeric)
    vif = pd.Series({c: variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns) if c != "const"})
    findings["vif_model_numeric"] = vif.round(2).sort_values(ascending=False).to_dict()
    parking = df.groupby(df["required_car_parking_spaces"] > 0)[C.TARGET].agg(["mean", "size"])
    findings["parking_leak_evidence"] = {("requested" if k else "not_requested"): {"cancel_rate": round(float(r["mean"]), 4), "n": int(r["size"])}
                                          for k, r in parking.iterrows()}
    findings["eda_scope"] = "training split only, except the time-shift figure which uses all rows"

    # Time shift: monthly cancel rate and median ADR
    full["ym"] = pd.to_datetime(dict(year=full.arrival_date_year, month=full.arrival_month_num, day=1))
    monthly = full.groupby("ym").agg(cancel_rate=(C.TARGET, "mean"), median_adr=("adr", "median"),
                                   median_lead=("lead_time", "median"), n=(C.TARGET, "size"))
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(monthly.index, monthly["cancel_rate"], marker="o", color="#e11d48")
    axes[0].set_title("Monthly cancellation rate (time shift)"); axes[0].set_ylabel("cancel rate")
    axes[1].plot(monthly.index, monthly["median_adr"], marker="o", color="#6366f1")
    axes[1].set_title("Monthly median ADR"); axes[1].set_ylabel("ADR")
    axes[2].plot(monthly.index, monthly["median_lead"], marker="o", color="#0d9488")
    axes[2].set_title("Monthly median lead time"); axes[2].set_ylabel("days")
    axes[2].axvline(pd.Timestamp("2017-05-03"), color="black", ls="--", label="train/test cutoff")
    axes[2].legend()
    save(fig, "09_time_shift_monthly.png")
    findings["time_shift"] = {
        "cancel_rate_by_year": full.groupby("arrival_date_year")[C.TARGET].mean().round(3).to_dict(),
        "median_adr_by_year": full.groupby("arrival_date_year")["adr"].median().round(2).to_dict(),
        "note": "2015 covers only Jul-Dec, so yearly comparisons are partial.",
    }

    country_share = df["country"].value_counts(normalize=True)
    rare = country_share[country_share < 0.005]
    findings["rare_countries"] = {"n_countries": int(df["country"].nunique()),
                                  "n_rare_below_0_5pct": int(len(rare)),
                                  "share_of_rows_in_rare": round(float(rare.sum()), 4)}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    country_share.head(15).plot(kind="bar", ax=ax, color="#0d9488")
    ax.axhline(0.005, color="red", ls="--", label="0.5% rarity threshold")
    ax.set_title("Top 15 countries share (long tail is grouped as 'infrequent')")
    ax.legend()
    save(fig, "10_country_long_tail.png")

    # Invalid combinations / quality checks
    findings["quality_checks_after_cleaning"] = {
        "children_plus_babies_without_adults": int(((df["adults"] == 0) & ((df["children"] + df["babies"]) > 0)).sum()),
        "adults_zero": int((df["adults"] == 0).sum()),
        "room_changed_reserved_vs_assigned_share_raw": round(float((raw["reserved_room_type"] != raw["assigned_room_type"]).mean()), 4),
    }

    # Correlation between lead-time and price (pricing influence hint)
    findings["spearman_leadtime_adr"] = round(float(df[["lead_time", "adr"]].corr(method="spearman").iloc[0, 1]), 3)

    dump_json(findings, "eda_findings.json")
    print("VIF:", vif.round(2).to_dict())
    print("cancel by lead bucket:\n", lead_tbl)
    print("cancel by adr quintile:\n", adr_tbl)
    print("skew:", skew, "kurt:", kurt)
    print("time shift:", findings["time_shift"])
    print("rare countries:", findings["rare_countries"])
    print("spearman lead-adr:", findings["spearman_leadtime_adr"])
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
