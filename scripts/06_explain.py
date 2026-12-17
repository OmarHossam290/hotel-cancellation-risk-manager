"""Step 06: Explainable AI with SHAP (global + local) and dependence plots for lead time and ADR.

Primary explainer: the selected linear model (LinearExplainer, exact SHAP values).
Cross-check: HistGradientBoosting (TreeExplainer), to test whether explanations agree across models.
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src import config as C  # noqa: E402
from src.data import dump_json, load_train_test  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402


def pretty(name: str) -> str:
    return (name.replace("hotel_", "hotel=").replace("deposit_type_", "deposit=")
            .replace("market_segment_", "segment=").replace("customer_type_", "customer=")
            .replace("meal_", "meal=").replace("distribution_channel_", "channel=")
            .replace("reserved_room_type_", "room=").replace("country_", "country="))


def main():
    X_tr, y_tr, X_te, y_te = load_train_test()
    model = joblib.load(C.MODELS_DIR / "risk_model.joblib")
    selected = model.metadata["model"]
    pre = model.pipeline[:-1]                       # features + preprocessing
    est = model.pipeline.named_steps["model"]        # fitted estimator

    bg = X_tr.sample(800, random_state=C.RANDOM_STATE)
    ex = X_te.sample(2000, random_state=C.RANDOM_STATE)
    names = [pretty(n) for n in pre.named_steps["preprocess"].get_feature_names_out()]
    Z_bg = pd.DataFrame(pre.transform(bg), columns=names)
    Z_ex = pd.DataFrame(pre.transform(ex), columns=names)

    if selected == "logistic_regression":
        explainer = shap.LinearExplainer(est, shap.maskers.Independent(Z_bg, max_samples=800))
    else:
        explainer = shap.TreeExplainer(est)
    sv = explainer.shap_values(Z_ex)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    expl = shap.Explanation(values=sv, base_values=np.repeat(float(np.ravel(explainer.expected_value)[-1]), len(Z_ex)),
                            data=Z_ex.values, feature_names=names)

    # ---- Global behaviour
    imp = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
    plt.figure()
    shap.summary_plot(sv, Z_ex, plot_type="bar", max_display=20, show=False)
    plt.title(f"Global importance (mean |SHAP|), {selected}")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "16_shap_global_bar.png", dpi=110, bbox_inches="tight"); plt.close()

    plt.figure()
    shap.summary_plot(sv, Z_ex, max_display=20, show=False)
    plt.title("SHAP beeswarm: direction and spread of effects (log-odds)")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / "17_shap_beeswarm.png", dpi=110, bbox_inches="tight"); plt.close()

    # ---- Dependence on the ORIGINAL units (days, EUR) so the effect is readable
    ex_raw = ex.copy()
    ex_raw["adr_per_guest"] = ex_raw["adr"] / (ex_raw["adults"] + ex_raw["children"] + ex_raw["babies"]).clip(lower=1)
    panels = [("lead_time", "lead_time", "Lead time (days)"),
              ("adr", "adr", "Price, ADR (EUR per night)"),
              ("adr_per_guest", "adr_per_guest", "Price per guest (EUR)")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    effects = {}
    for ax, (feat, raw_col, xlabel) in zip(axes, panels):
        j = names.index(feat)
        ax.scatter(ex_raw[raw_col].clip(upper=ex_raw[raw_col].quantile(0.99)), sv[:, j], s=8, alpha=0.4, color="#0d9488")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("SHAP contribution (log-odds of cancel)")
        ax.set_title(f"Effect of {feat} (x clipped at 99th pct)")
        lo_q, hi_q = np.percentile(ex_raw[raw_col], [10, 90])
        pos_lo = int(np.argmin(np.abs(ex_raw[raw_col].values - lo_q)))
        pos_hi = int(np.argmin(np.abs(ex_raw[raw_col].values - hi_q)))
        effects[feat] = {"raw_p10": round(float(lo_q), 2), "raw_p90": round(float(hi_q), 2),
                         "logodds_change_p10_to_p90": round(float(sv[pos_hi, j] - sv[pos_lo, j]), 4)}
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "18_shap_dependence_leadtime_adr.png", dpi=110); plt.close(fig)

    # ---- Local behaviour: three real test bookings (canceled & flagged, kept & safe, borderline)
    ex_prob = model.calibrated_probability(ex)
    idx_high = int(np.argmax(ex_prob * (ex.index.map(lambda _: 1))))
    idx_low = int(np.argmin(ex_prob))
    idx_mid = int(np.argmin(np.abs(ex_prob - model.threshold)))
    local = {}
    for tag, i in [("high_risk", idx_high), ("low_risk", idx_low), ("near_threshold", idx_mid)]:
        row = sv[i]
        top = np.argsort(-np.abs(row))[:8]
        local[tag] = {
            "calibrated_probability": round(float(ex_prob[i]), 4),
            "actual_is_canceled": int(y_te.loc[ex.index[i]]),
            "base_value_logodds": round(float(expl.base_values[i]), 4),
            "top_contributors": [{"feature": names[j], "value": round(float(Z_ex.iloc[i, j]), 3),
                                  "shap_logodds": round(float(row[j]), 4)} for j in top],
            "raw_booking": ex.iloc[i][["hotel", "lead_time", "adr", "deposit_type", "market_segment",
                                       "adults", "children", "babies", "total_of_special_requests"]].to_dict(),
        }
        fig = plt.figure()
        shap.plots.waterfall(shap.Explanation(values=row, base_values=expl.base_values[i],
                                              data=Z_ex.iloc[i].values, feature_names=names), max_display=10, show=False)
        plt.title(f"Local explanation: {tag} (p={ex_prob[i]:.2f}, actual={int(y_te.loc[ex.index[i]])})")
        plt.tight_layout(); plt.savefig(C.FIG_DIR / f"19_shap_local_{tag}.png", dpi=110, bbox_inches="tight"); plt.close()

    # ---- Cross-check with the boosting model: do explanations agree?
    hgb_params = json.loads((C.METRICS_DIR / "best_params_hist_gradient_boosting.json").read_text())["best_params"]
    hgb = build_pipeline("hist_gradient_boosting", params=hgb_params).fit(X_tr, y_tr)
    hgb_pre = hgb[:-1]
    Zh = pd.DataFrame(hgb_pre.transform(ex), columns=names)
    hgb_sv = np.asarray(shap.TreeExplainer(hgb.named_steps["model"]).shap_values(Zh))
    if hgb_sv.ndim == 3:
        hgb_sv = hgb_sv[:, :, 1]
    hgb_imp = pd.Series(np.abs(hgb_sv).mean(axis=0), index=names).sort_values(ascending=False)
    rho, _ = spearmanr(imp.reindex(names).values, hgb_imp.reindex(names).values)

    # Direction check: does a longer lead time raise predicted cancellation in both models?
    dir_lr = float(np.corrcoef(Z_ex["lead_time"], sv[:, names.index("lead_time")])[0, 1])
    dir_hgb = float(np.corrcoef(Zh["lead_time"], hgb_sv[:, names.index("lead_time")])[0, 1])

    summary = {
        "explained_model": selected,
        "background_rows": int(len(bg)), "explained_rows": int(len(ex)),
        "top20_global_importance": {k: round(float(v), 4) for k, v in imp.head(20).items()},
        "cross_check_model": "hist_gradient_boosting",
        "cross_check_top10_hgb": {k: round(float(v), 4) for k, v in hgb_imp.head(10).items()},
        "spearman_rank_agreement_all_features": round(float(rho), 3),
        "lead_time_shap_vs_value_corr": {"logistic": round(dir_lr, 3), "hist_gb": round(dir_hgb, 3)},
        "local_examples": local,
        "effect_10th_to_90th_percentile": effects,
    }
    dump_json(summary, "xai_summary.json")
    print("top10 global:", list(imp.head(10).index))
    print("top10 HGB:", list(hgb_imp.head(10).index))
    print("spearman agreement:", round(rho, 3), "| lead_time direction LR/HGB:", round(dir_lr, 3), round(dir_hgb, 3))
    for k, v in local.items():
        print(k, v["calibrated_probability"], v["actual_is_canceled"], [t["feature"] for t in v["top_contributors"][:4]])


if __name__ == "__main__":
    main()
