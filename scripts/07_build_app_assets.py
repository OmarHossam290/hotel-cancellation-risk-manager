"""Step 07: build the assets the app needs: input schema, SHAP background, and a sample batch file."""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.data import load_train_test  # noqa: E402
from src.schema import CATEGORICAL_FIELDS, NUMERIC_SPEC, MONTH_FIELD, SCHEMA_PATH  # noqa: E402


def main():
    X_tr, y_tr, X_te, y_te = load_train_test()
    model = joblib.load(C.MODELS_DIR / "risk_model.joblib")

    cat = {}
    for f in CATEGORICAL_FIELDS:
        vc = X_tr[f].value_counts()
        cat[f] = {"allowed": sorted(vc.index.astype(str).tolist()),
                  "most_common": str(vc.index[0]),
                  "top_counts": {str(k): int(v) for k, v in vc.head(12).items()}}
    schema = {
        "numeric": {k: {kk: vv for kk, vv in v.items()} for k, v in NUMERIC_SPEC.items()},
        "categorical": cat,
        "month_field": MONTH_FIELD,
        "months": C.MONTH_NAMES,
        "feature_columns": list(X_tr.columns),
        "model": model.metadata.get("model"),
        "threshold": model.threshold,
        "calibration": model.calibration_method,
    }
    SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
    import json
    SCHEMA_PATH.write_text(json.dumps(schema, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # SHAP background for the linear model, in transformed space
    pre = model.pipeline[:-1]
    bg_raw = X_tr.sample(800, random_state=C.RANDOM_STATE)
    bg = pre.transform(bg_raw)
    names = list(pre.named_steps["preprocess"].get_feature_names_out())
    np.savez(C.MODELS_DIR / "shap_background.npz", background=bg, names=np.array(names, dtype=object))

    # Sample batch file (raw booking columns only, no target)
    sample = X_te.sample(60, random_state=C.RANDOM_STATE)[list(NUMERIC_SPEC) + [MONTH_FIELD] + CATEGORICAL_FIELDS]
    sample_path = ROOT / "data" / "sample_batch.csv"
    sample.to_csv(sample_path, index=False)
    print("schema written:", SCHEMA_PATH, "| categories:", {k: len(v["allowed"]) for k, v in cat.items()})
    print("background shape:", bg.shape, "| features:", len(names))
    print("sample batch:", sample_path, sample.shape)


if __name__ == "__main__":
    main()
