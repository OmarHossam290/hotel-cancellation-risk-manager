"""Step 08: sensitivity of conclusions to two judgment calls.

A) Duplicate handling: drop exact duplicates (main choice) vs keep them.
B) Split design: time-aware split (main) vs random stratified split (what a naive project would do).
Same tuned Logistic Regression in every scenario. Scored on that scenario's own test set.
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src import config as C  # noqa: E402
from src.data import clean, drop_non_features, dump_json, load_raw, time_split  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402


def run(dedupe: bool, split: str, without=()):
    df, _ = clean(load_raw(), drop_duplicates=dedupe)
    df = drop_non_features(df).drop(columns=list(without))
    for col in without:
        df[col] = "masked"
    if split == "time":
        tr, te, _ = time_split(df)
    else:
        tr, te = train_test_split(df, test_size=C.TEST_FRACTION, stratify=df[C.TARGET],
                                  random_state=C.RANDOM_STATE)
    params = json.loads((C.METRICS_DIR / "best_params_logistic_regression.json").read_text())["best_params"]
    pipe = build_pipeline("logistic_regression", params=params).fit(tr.drop(columns=[C.TARGET]), tr[C.TARGET])
    p = pipe.predict_proba(te.drop(columns=[C.TARGET]))[:, 1]
    y = te[C.TARGET].values
    return {"rows_train": int(len(tr)), "rows_test": int(len(te)),
            "cancel_rate_train": round(float(tr[C.TARGET].mean()), 4),
            "cancel_rate_test": round(float(y.mean()), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "brier_raw": round(float(brier_score_loss(y, p)), 4)}


def main():
    out = {}
    for dedupe in [True, False]:
        for split in ["time", "random"]:
            key = f"{'dedupe' if dedupe else 'keep_duplicates'}__{split}_split"
            out[key] = run(dedupe, split)
            print(key, out[key], flush=True)
    out["without_country__time_split"] = run(True, "time", without=("country",))
    print(out["without_country__time_split"])
    dump_json(out, "sensitivity.json")


if __name__ == "__main__":
    main()
