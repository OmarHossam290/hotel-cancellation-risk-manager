"""Step 03: default (untuned) baselines with time-aware CV on TRAINING data.

Usage: python scripts/03_baselines.py <model_name> [--no-engineered]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from src import config as C  # noqa: E402
from src.data import dump_json, load_train_test  # noqa: E402
from src.pipeline import MODEL_NAMES, build_pipeline  # noqa: E402
from src.validation import cv_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODEL_NAMES)
    ap.add_argument("--no-engineered", action="store_true", help="ablation: drop engineered features")
    args = ap.parse_args()
    add_eng = not args.no_engineered

    X_tr, y_tr, _, _ = load_train_test()
    pipe = build_pipeline(args.model, add_engineered=add_eng)
    res = cv_scores(pipe, X_tr, y_tr)
    tag = "eng" if add_eng else "noeng"
    out = dump_json({"model": args.model, "features": "with_engineered" if add_eng else "without_engineered",
                     "cv": res}, f"baseline_{args.model}_{tag}.json")
    keys = ["roc_auc", "average_precision", "f1", "precision", "recall", "accuracy", "fit_seconds"]
    s = {k: round(res[k]["mean"], 4) for k in keys}
    print(args.model, tag, s)
    print("saved", out)


if __name__ == "__main__":
    main()
