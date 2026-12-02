"""Stage 1 of the DE/ODE plan: full-feature baselines + hyperparameter tuning.

For every dataset and model (XGBoost, LightGBM, CatBoost):
  1. library default and Optuna-tuned parameters are scored with 5-fold CV
     Macro-F1 on the TRAIN part (the test part is not used for any decision);
  2. the better of the two (CV mean) is the "chosen" setting;
  3. default and chosen settings are trained on the whole training part with
     seeds 1..n_runs and evaluated on the test part (Macro-F1, balanced accuracy,
     ROC-AUC, accuracy, fit time).
Finished (dataset, model) pairs are saved as they finish, so a re-run resumes.

  python scripts/protocol_v2/stage1_baselines.py --out results/protocol_v2/stage1
  python scripts/protocol_v2/summarize_stage1.py --out results/protocol_v2/stage1
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import pandas as pd
from joblib import Parallel, delayed

from evoxfs.protocol import load_dataset, load_protocol, make_split, test_report, tune_model


def job(name, model, cfg, out, timeout):
    path = os.path.join(out, "pairs", f"{name}__{model}.pkl")
    if os.path.exists(path):
        return path
    warnings.filterwarnings("ignore")
    X, y = load_dataset(name, cfg["raw_dir"])
    split = make_split(name, X, y, cfg["test_size"], cfg["split_seed"])
    tuned = tune_model(model, split, cfg, timeout=timeout)
    trials = tuned["trials"].assign(Dataset=name, Model=model)
    default = trials.iloc[0]
    chosen = tuned["chosen"]
    rows = []
    for option, rec in [("Default", default), ("Chosen", chosen)]:
        for run in range(1, cfg["n_runs"] + 1):
            rows.append({"Dataset": name, "Model": model, "Option": option,
                         "Chosen from": rec["Option"], "Run": run,
                         "Samples": len(y), "Features": X.shape[1], "Classes": len(set(y)),
                         "CV Macro-F1": rec["CV Macro-F1"], "CV std": rec["CV std"],
                         **test_report(model, rec["params"], run, split)})
    pd.to_pickle({"trials": trials, "test": pd.DataFrame(rows),
                  "chosen_params": dict(chosen["params"]), "chosen_option": chosen["Option"],
                  "tuning_time": tuned["tuning_time"]}, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/protocol_v2/stage1")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--n-trials", type=int)
    ap.add_argument("--runs", type=int)
    ap.add_argument("--timeout", type=float, default=None, help="seconds of tuning per (dataset, model)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    cfg = load_protocol()
    if args.n_trials:
        cfg["tuning"]["n_trials"] = args.n_trials
    if args.runs:
        cfg["n_runs"] = args.runs
    datasets = args.datasets or cfg["datasets_low"]
    models = args.models or cfg["models"]
    os.makedirs(os.path.join(args.out, "pairs"), exist_ok=True)
    for name in datasets:                    # download once, before the parallel jobs
        load_dataset(name, cfg["raw_dir"])
    t = time.perf_counter()
    # slowest pairs first (many features x CatBoost), so the 4 cores stay busy until the end
    pairs = sorted([(d, m) for d in datasets for m in models],
                   key=lambda p: -(load_dataset(p[0], cfg["raw_dir"])[0].size * (3 if p[1] == "CatBoost" else 1)))
    paths = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(job)(d, m, cfg, args.out, args.timeout) for d, m in pairs)
    parts = [pd.read_pickle(p) for p in paths]
    pd.concat([p["trials"] for p in parts]).assign(params=lambda d: d["params"].map(json.dumps)) \
        .to_csv(os.path.join(args.out, "stage1_tuning_trials.csv"), index=False)
    pd.concat([p["test"] for p in parts]).to_csv(os.path.join(args.out, "stage1_test_runs.csv"), index=False)
    chosen = [{"Dataset": d, "Model": m, "Chosen option": p["chosen_option"],
               "Tuning time (s)": p["tuning_time"], "params": json.dumps(p["chosen_params"])}
              for (d, m), p in zip(pairs, parts)]
    pd.DataFrame(chosen).to_csv(os.path.join(args.out, "stage1_chosen_params.csv"), index=False)
    print(f"done in {(time.perf_counter() - t) / 60:.1f} min")


if __name__ == "__main__":
    main()
