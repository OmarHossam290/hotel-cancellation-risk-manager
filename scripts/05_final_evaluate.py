"""Step 05: final model selection, calibration, threshold, one-time test evaluation, error analysis.

Selection uses time-aware CV on the training set only. The test set is touched once, for the
final report. Calibration and threshold come from out-of-fold predictions inside the training set.
"""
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
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,  # noqa: E402
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

from src import config as C  # noqa: E402
from src.data import dump_json, load_train_test  # noqa: E402
from src.pipeline import MODEL_LABELS, MODEL_NAMES, build_pipeline  # noqa: E402
from src.risk_model import RiskModel, _logit  # noqa: E402
from src.validation import metric_dict  # noqa: E402

sns_palette = {"logistic_regression": "#0d9488", "random_forest": "#6366f1", "hist_gradient_boosting": "#f59e0b"}


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def oof_predictions(pipe, X, y):
    """Out-of-fold scores for every training row that is validated at least once."""
    oof = pd.Series(np.nan, index=X.index)
    for tr, va in TimeSeriesSplit(n_splits=C.N_CV_SPLITS).split(X):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        oof.iloc[va] = m.predict_proba(X.iloc[va])[:, 1]
    mask = oof.notna()
    return oof[mask].values, y[mask].values


def fit_calibrator(raw, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)
    plat = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw).reshape(-1, 1), y)
    cands = {
        "isotonic": (iso, brier_score_loss(y, iso.predict(raw))),
        "platt": (plat, brier_score_loss(y, plat.predict_proba(_logit(raw).reshape(-1, 1))[:, 1])),
    }
    method = min(cands, key=lambda k: cands[k][1])
    return method, cands[method][0], {k: round(v[1], 5) for k, v in cands.items()}


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    i = int(np.nanargmax(f1))
    return float(thr[i]), float(f1[i])


def main():
    X_tr, y_tr, X_te, y_te = load_train_test()
    tuned, results = {}, {}
    for name in MODEL_NAMES:
        params = None
        pj = C.METRICS_DIR / f"best_params_{name}.json"
        if pj.exists():
            import json
            params = json.loads(pj.read_text())["best_params"]
        tuned[name] = params

    # 1) Default vs tuned, fitted on full training set, scored on test ONCE
    for name in MODEL_NAMES:
        for label, params in [("default", None), ("tuned", tuned[name])]:
            pipe = build_pipeline(name, params=params).fit(X_tr, y_tr)
            p = pipe.predict_proba(X_te)[:, 1]
            results[f"{name}__{label}"] = {"model": MODEL_LABELS[name], "variant": label,
                                           "test": metric_dict(y_te, p)}
            print(name, label, {k: round(v, 4) for k, v in results[f"{name}__{label}"]["test"].items()}, flush=True)

    # 2) Select by CV (tuned models only), never by test
    cv_best = {}
    for name in MODEL_NAMES:
        pj = C.METRICS_DIR / f"best_params_{name}.json"
        cv_best[name] = float(__import__("json").loads(pj.read_text())["best_cv_roc_auc"])
    selected = max(cv_best, key=cv_best.get)
    print("selected by CV:", selected, cv_best)

    # 3) Calibration and threshold from out-of-fold predictions on TRAINING data only
    base = build_pipeline(selected, params=tuned[selected])
    oof_raw, oof_y = oof_predictions(base, X_tr, y_tr)
    method, calibrator, brier_oof = fit_calibrator(oof_raw, oof_y)
    oof_cal = (calibrator.predict(oof_raw) if method == "isotonic"
               else calibrator.predict_proba(_logit(oof_raw).reshape(-1, 1))[:, 1])
    thr, f1_oof = best_threshold(oof_y, oof_cal)
    print("calibration:", method, brier_oof, "threshold:", round(thr, 4), "oof F1:", round(f1_oof, 4))

    # 4) Fit the deployable model on the full training set and score test once
    final_pipe = build_pipeline(selected, params=tuned[selected]).fit(X_tr, y_tr)
    model = RiskModel(final_pipe, calibrator=calibrator, calibration_method=method, threshold=thr,
                      feature_columns=list(X_tr.columns),
                      metadata={"model": selected, "selected_by": "time-aware CV roc_auc",
                                "train_rows": len(X_tr), "test_rows": len(X_te),
                                "calibration": method, "threshold_source": "OOF F1 on training data"})
    raw_te = model.raw_score(X_te)
    cal_te = model.calibrated_probability(X_te)
    raw_m = metric_dict(y_te, raw_te, threshold=0.5)
    cal_m = metric_dict(y_te, cal_te, threshold=thr)
    reliability = {
        "brier_raw": float(brier_score_loss(y_te, raw_te)),
        "brier_calibrated": float(brier_score_loss(y_te, cal_te)),
        "ece_raw": ece(y_te.values, raw_te), "ece_calibrated": ece(y_te.values, cal_te),
        "mean_raw_score_test": float(raw_te.mean()), "mean_calibrated_test": float(cal_te.mean()),
        "actual_cancel_rate_test": float(y_te.mean()),
        "calibration_brier_candidates_oof": brier_oof,
    }
    # Default vs tuned table summary + final
    final = {
        "selected_model": selected, "selection_rule": "highest tuned CV roc_auc on training data",
        "comparison": results,
        "final_raw_score_at_0_5": raw_m,
        "final_calibrated_at_selected_threshold": cal_m,
        "reliability": reliability,
    }
    dump_json(final, "final_test_results.json")
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, C.MODELS_DIR / "risk_model.joblib")

    # 5) Figures
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for lab, p, col in [("raw score (uncalibrated)", raw_te, "#94a3b8"), ("calibrated", cal_te, "#0d9488")]:
        frac, mean = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=lab, color=col)
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.set_xlabel("predicted"); ax.set_ylabel("observed cancel rate"); ax.set_title("Reliability (test set)")
    ax.legend(); fig.tight_layout(); fig.savefig(C.FIG_DIR / "11_calibration_curve.png", dpi=110); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fpr, tpr, _ = roc_curve(y_te, cal_te)
    axes[0].plot(fpr, tpr, color="#0d9488", label=f"AUC={roc_auc_score(y_te, cal_te):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--"); axes[0].set_title("ROC (test)"); axes[0].legend()
    pr, rc, _ = precision_recall_curve(y_te, cal_te)
    axes[1].plot(rc, pr, color="#6366f1", label=f"AP={average_precision_score(y_te, cal_te):.3f}")
    axes[1].axhline(y_te.mean(), color="k", ls="--", label="baseline (cancel rate)")
    axes[1].set_title("Precision-Recall (test)"); axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision")
    axes[1].legend()
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "12_roc_pr_curves.png", dpi=110); plt.close(fig)

    cm = confusion_matrix(y_te, (cal_te >= thr).astype(int))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="black")
    ax.set_xticks([0, 1], ["Pred kept", "Pred canceled"]); ax.set_yticks([0, 1], ["Actual kept", "Actual canceled"])
    ax.set_title(f"Confusion matrix (threshold={thr:.2f})")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "13_confusion_matrix.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"{v['model']}\n({v['variant']})" for v in results.values()]
    aucs = [v["test"]["roc_auc"] for v in results.values()]
    ax.bar(range(len(aucs)), aucs, color=[sns_palette[k.split("__")[0]] for k in results])
    ax.set_xticks(range(len(aucs)), labels, fontsize=7); ax.set_ylim(0.6, 0.9)
    for i, a in enumerate(aucs):
        ax.text(i, a + 0.003, f"{a:.3f}", ha="center")
    ax.set_title("Test ROC-AUC: default vs tuned (test used only for reporting)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "14_model_comparison_test.png", dpi=110); plt.close(fig)

    # 6) Error analysis on test (calibrated probs at selected threshold)
    df_err = X_te.copy()
    df_err["y"] = y_te.values
    df_err["p"] = cal_te
    df_err["pred"] = (cal_te >= thr).astype(int)
    df_err["error"] = np.where(df_err.pred == df_err.y, "correct", np.where(df_err.pred == 1, "false_alarm", "missed_cancel"))
    df_err["lead_bucket"] = pd.cut(df_err.lead_time, [-1, 7, 30, 90, 180, 365, 1000],
                                   labels=["0-7d", "8-30d", "31-90d", "91-180d", "181-365d", ">365d"]).astype(str)
    df_err["adr_quintile"] = pd.qcut(df_err.adr, 5, labels=["Q1 low", "Q2", "Q3", "Q4", "Q5 high"]).astype(str)
    breakdown = {}
    for col in ["lead_bucket", "adr_quintile", "market_segment", "deposit_type", "hotel"]:
        g = df_err.groupby(col).agg(n=("y", "size"), actual_cancel_rate=("y", "mean"),
                                    predicted_cancel_rate=("pred", "mean"),
                                    accuracy=("error", lambda s: (s == "correct").mean()),
                                    false_alarm=("error", lambda s: (s == "false_alarm").mean()),
                                    missed_cancel=("error", lambda s: (s == "missed_cancel").mean()))
        breakdown[col] = g.round(3).reset_index().to_dict(orient="records")
    worst = df_err[df_err.error != "correct"].assign(abs_gap=lambda d: (d.p - d.y).abs()) \
        .sort_values("abs_gap", ascending=False).head(10)[["lead_time", "adr", "deposit_type", "market_segment",
                                                          "y", "p"]].round(3)
    dump_json({"breakdown": breakdown, "worst_errors": worst.to_dict(orient="records"),
               "error_counts": df_err.error.value_counts().to_dict()}, "error_analysis.json")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    t = pd.DataFrame(breakdown["lead_bucket"]).set_index("lead_bucket")
    t[["actual_cancel_rate", "predicted_cancel_rate", "accuracy"]].plot(kind="bar", ax=axes[0])
    axes[0].set_title("Test: actual vs predicted cancel rate by lead time"); axes[0].tick_params(axis="x", rotation=0)
    t = pd.DataFrame(breakdown["adr_quintile"]).set_index("adr_quintile")
    t[["false_alarm", "missed_cancel"]].plot(kind="bar", ax=axes[1], color=["#f59e0b", "#e11d48"])
    axes[1].set_title("Test: error rates by ADR quintile"); axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "15_error_analysis.png", dpi=110); plt.close(fig)

    print("\nFINAL raw@0.5:", {k: round(v, 4) for k, v in raw_m.items()})
    print("FINAL calibrated@thr:", {k: round(v, 4) for k, v in cal_m.items()})
    print("reliability:", {k: round(v, 4) if isinstance(v, float) else v for k, v in reliability.items()})
    print("error counts:", df_err.error.value_counts().to_dict())


if __name__ == "__main__":
    main()
