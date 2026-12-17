"""Step 09: systematic data-leakage audit. Every check writes evidence to reports/metrics/leakage_audit.json."""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import json  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src import config as C  # noqa: E402
from src.data import arrival_dates, clean, drop_non_features, dump_json, load_raw, load_train_test, time_split  # noqa: E402
from src.features import BookingFeatureEngineer, feature_groups  # noqa: E402


def main():
    checks, results = {}, {}
    X_tr, y_tr, X_te, y_te = load_train_test()
    model = joblib.load(C.MODELS_DIR / "risk_model.joblib")
    feats = list(model.feature_columns)

    # 1. Outcome-revealing and identifier columns must not be model inputs
    forbidden = C.LEAKAGE_COLS + C.ID_COLS + C.CHECKIN_ONLY_COLS + [C.TARGET]
    used_forbidden = [c for c in forbidden if c in feats or c in X_tr.columns or c in X_te.columns]
    results["forbidden_columns_present"] = used_forbidden
    checks["1_forbidden_columns_absent"] = len(used_forbidden) == 0

    # 2. Temporal order: every test arrival is after every training arrival
    d_tr, d_te = arrival_dates(X_tr), arrival_dates(X_te)
    results["train_arrival_range"] = [str(d_tr.min().date()), str(d_tr.max().date())]
    results["test_arrival_range"] = [str(d_te.min().date()), str(d_te.max().date())]
    checks["2_train_strictly_before_test"] = bool(d_tr.max() < d_te.min())

    # 3. Exact duplicate rows across train and test (duplicates must not straddle the split)
    raw_clean, _ = clean(load_raw())
    feat_only = drop_non_features(raw_clean)
    tr_full, te_full, _ = time_split(feat_only)
    key = list(feat_only.columns)
    merged = te_full.merge(tr_full[key].drop_duplicates(), on=key, how="inner")
    results["exact_rows_in_both_train_and_test"] = int(len(merged))
    checks["3_no_exact_duplicates_across_split"] = len(merged) == 0

    # 4. Scalers / winsorisers / encoders were fitted on TRAINING data only.
    # Recompute the learned statistics from the training matrix and compare with the saved pipeline.
    pre = model.pipeline.named_steps["preprocess"]
    fe = model.pipeline.named_steps["features"]
    Ftr = fe.transform(X_tr)
    skew_pipe = pre.named_transformers_["skew"]
    win = skew_pipe.named_steps["winsor"]
    skew_cols = feature_groups(True)[0]
    hi_recomputed = np.nanquantile(Ftr[skew_cols].astype(float).values, 0.999, axis=0)
    results["winsor_hi_max_abs_diff_vs_train_quantile"] = float(np.max(np.abs(win.hi_ - hi_recomputed)))
    checks["4a_winsor_bounds_from_train"] = results["winsor_hi_max_abs_diff_vs_train_quantile"] < 1e-6

    scale = skew_pipe.named_steps["scale"]
    Ztr_log = np.log1p(np.clip(Ftr[skew_cols].astype(float).values, win.lo_, win.hi_))
    results["scaler_mean_max_abs_diff_vs_train"] = float(np.max(np.abs(scale.mean_ - Ztr_log.mean(axis=0))))
    checks["4b_scaler_mean_from_train"] = results["scaler_mean_max_abs_diff_vs_train"] < 1e-6

    ohe = pre.named_transformers_["cat"].named_steps["ohe"]
    train_cats = {c: sorted(map(str, X_tr[c].unique())) for c in feature_groups(True)[2]}
    fitted_cats = {c: sorted(map(str, cats)) for c, cats in zip(feature_groups(True)[2], ohe.categories_)}
    cat_match = all(set(train_cats[c]) >= set(fitted_cats[c]) - {"infrequent_sklearn"} for c in train_cats)
    results["encoder_categories_subset_of_train"] = cat_match
    checks["4c_encoder_levels_from_train"] = bool(cat_match)

    # 5. Test categories never seen in training (reported, they are handled by the 'infrequent' bucket)
    unseen = {c: int((~X_te[c].astype(str).isin(X_tr[c].astype(str))).sum()) for c in feature_groups(True)[2]}
    results["test_rows_with_unseen_category"] = {k: v for k, v in unseen.items() if v > 0}

    # 6. Single-feature signal scan on TRAINING data: a feature that alone predicts the target almost perfectly is suspicious
    Ftr_raw = Ftr.copy()
    scan = {}
    for c in Ftr_raw.columns:
        s = Ftr_raw[c]
        if s.dtype == object or str(s.dtype).startswith("str"):
            s = pd.factorize(s)[0]
        try:
            scan[c] = round(float(roc_auc_score(y_tr, np.asarray(s, dtype=float))), 4)
        except ValueError:
            continue
    flipped = {c: max(a, 1 - a) for c, a in scan.items()}
    top = dict(sorted(flipped.items(), key=lambda kv: -kv[1])[:10])
    results["single_feature_auc_top10_train"] = top
    checks["6_no_single_feature_near_perfect"] = max(flipped.values()) < 0.95

    pure = []
    for c in X_tr.columns:
        key = X_tr[c] > 0 if pd.api.types.is_numeric_dtype(X_tr[c]) else X_tr[c]
        for value, row in y_tr.groupby(key).agg(["mean", "size"]).iterrows():
            if row["size"] >= 500 and row["mean"] in (0.0, 1.0):
                pure.append({"column": c, "value": str(value), "rows": int(row["size"]), "cancel_rate": float(row["mean"])})
    results["large_groups_with_pure_outcome"] = pure
    checks["9_no_large_group_with_pure_outcome"] = len(pure) == 0

    # 7. Threshold must be re-derivable from out-of-fold TRAINING predictions alone.
    # Recompute OOF scores on training data, apply the saved calibrator, pick the best-F1 threshold,
    # and compare with the threshold stored in the model. Test rows are never touched here.
    import json
    from sklearn.base import clone
    from sklearn.metrics import precision_recall_curve
    from sklearn.model_selection import TimeSeriesSplit
    from src.pipeline import build_pipeline
    from src.risk_model import _logit
    sel = model.metadata["model"]
    params = json.loads((C.METRICS_DIR / f"best_params_{sel}.json").read_text())["best_params"]
    base = build_pipeline(sel, params=params)
    oof = np.full(len(X_tr), np.nan)
    for tr_i, va_i in TimeSeriesSplit(n_splits=C.N_CV_SPLITS).split(X_tr):
        m = clone(base).fit(X_tr.iloc[tr_i], y_tr.iloc[tr_i])
        oof[va_i] = m.predict_proba(X_tr.iloc[va_i])[:, 1]
    mask = ~np.isnan(oof)
    if model.calibration_method == "isotonic":
        oof_cal = model.calibrator.predict(oof[mask])
    else:
        oof_cal = model.calibrator.predict_proba(_logit(oof[mask]).reshape(-1, 1))[:, 1]
    prec, rec, thr = precision_recall_curve(y_tr.values[mask], oof_cal)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    recomputed_thr = float(thr[int(np.nanargmax(f1))])
    results["threshold_recomputed_from_train_oof"] = round(recomputed_thr, 4)
    results["threshold_saved"] = round(model.threshold, 4)
    results["calibration_method"] = model.calibration_method
    checks["7_threshold_rederived_from_train_oof_only"] = abs(recomputed_thr - model.threshold) < 1e-3

    # 8. Model selection must be re-derivable from training CV scores alone (no test score involved).
    cv_scores_tuned = {n: json.loads((C.METRICS_DIR / f"best_params_{n}.json").read_text())["best_cv_roc_auc"]
                       for n in ["logistic_regression", "random_forest", "hist_gradient_boosting"]}
    rederived = max(cv_scores_tuned, key=cv_scores_tuned.get)
    results["selection_from_cv_scores"] = {k: round(v, 4) for k, v in cv_scores_tuned.items()}
    results["selected_by_rule"] = rederived
    results["selected_saved"] = model.metadata["model"]
    checks["8_selection_rederived_from_cv_only"] = rederived == model.metadata["model"]
    # Honest disclosure: the test set was scored for reporting in several scripts (listed below).
    results["test_scoring_events_reporting_only"] = [
        "05_final_evaluate: default and tuned models on test (comparison table)",
        "05_final_evaluate: final model on test (headline metrics)",
        "08_sensitivity: four data scenarios, each on its own test set",
        "06_explain and 07_build_app_assets: test rows used only as examples",
    ]

    # 9. Post-booking fields: known to change after the booking, flagged for disclosure, not removed
    results["post_booking_fields_kept"] = ["booking_changes", "total_of_special_requests", "country"]
    results["note_post_booking"] = ("These are recorded as of the day before arrival and can differ from the values at booking time. "
                                    "They are kept and disclosed in REPORT.md section 11.")

    out = {"checks_passed": {k: bool(v) for k, v in checks.items()},
           "all_passed": bool(all(checks.values())), "evidence": results}
    dump_json(out, "leakage_audit.json")
    for k, v in checks.items():
        print(("PASS" if v else "FAIL"), k)
    print("top single-feature AUCs (train):", top)
    print("exact rows in both splits:", results["exact_rows_in_both_train_and_test"])
    print("unseen test categories:", results["test_rows_with_unseen_category"])


if __name__ == "__main__":
    main()
