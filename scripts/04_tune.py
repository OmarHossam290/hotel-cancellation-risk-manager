"""Step 04: hyperparameter search on TRAINING data with time-aware CV (resumable).

The sandbox has 1 CPU and a per-call time limit, so the search is split across calls.
Each call evaluates candidates until the time budget is used. Progress is saved to JSON,
and the next call resumes where the last one stopped.

Usage: python scripts/04_tune.py <model_name> [--budget 220] [--n-iter 12]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from sklearn.model_selection import ParameterSampler  # noqa: E402

from src import config as C  # noqa: E402
from src.data import dump_json, load_train_test  # noqa: E402
from src.pipeline import MODEL_NAMES, TUNE_SPACES, build_pipeline  # noqa: E402
from src.validation import cv_scores  # noqa: E402


def _clean(params):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODEL_NAMES)
    ap.add_argument("--budget", type=float, default=220, help="seconds allowed in this call")
    ap.add_argument("--n-iter", type=int, default=12)
    args = ap.parse_args()

    state_path = C.METRICS_DIR / f"tuning_{args.model}.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"trials": []}
    candidates = list(ParameterSampler(TUNE_SPACES[args.model], n_iter=args.n_iter, random_state=C.RANDOM_STATE))
    done_keys = {json.dumps(t["params"], sort_keys=True) for t in state["trials"]}

    X_tr, y_tr, _, _ = load_train_test()
    t_start = time.perf_counter()
    last_cost = None
    for i, params in enumerate(candidates):
        params = _clean(params)
        key = json.dumps(params, sort_keys=True)
        if key in done_keys:
            continue
        elapsed = time.perf_counter() - t_start
        if last_cost is not None and elapsed + last_cost > args.budget:
            break
        t0 = time.perf_counter()
        res = cv_scores(build_pipeline(args.model, params=params), X_tr, y_tr)
        last_cost = time.perf_counter() - t0
        trial = {"id": i, "params": params,
                 "roc_auc": res["roc_auc"]["mean"], "roc_auc_std": res["roc_auc"]["std"],
                 "average_precision": res["average_precision"]["mean"],
                 "f1": res["f1"]["mean"], "fit_seconds": res["fit_seconds"]["mean"],
                 "cv_seconds": round(last_cost, 1)}
        state["trials"].append(trial)
        done_keys.add(key)
        print(f"[{len(state['trials'])}/{len(candidates)}] roc_auc={trial['roc_auc']:.4f} "
              f"pr_auc={trial['average_precision']:.4f} f1={trial['f1']:.4f} "
              f"cv_s={last_cost:.0f} {params}", flush=True)
        dump_json(state, state_path.name)

    dump_json(state, state_path.name)
    remaining = len(candidates) - len(state["trials"])
    if remaining <= 0:
        best = max(state["trials"], key=lambda t: t["roc_auc"])
        dump_json({"model": args.model, "selection_metric": "roc_auc (time-aware CV, training only)",
                   "best_params": best["params"], "best_cv_roc_auc": best["roc_auc"],
                   "n_candidates": len(candidates)}, f"best_params_{args.model}.json")
        print("DONE. best:", best["params"], round(best["roc_auc"], 4))
    else:
        print(f"{remaining} candidates still pending. Run again to continue.")


if __name__ == "__main__":
    main()
