"""Stages 2-4 of the DE/ODE plan (feature selection), one script.

  --stage init     I1..I5 with fitness F1 (stage2_fitness), plain DE
  --stage fitness  F1..F3 with the init given by --init (best of stage 2), plain DE
  --stage deode    DE vs ODE with --init and --fitness (best of stages 2 and 3)

The classifier and its parameters are fixed by stage 1: --model names it and its
chosen parameters are read from stage1_chosen_params.csv (--stage1 folder).
Every (dataset, variant, run) result is checkpointed, so a re-run resumes.

  python scripts/protocol_v2/run_stage.py --stage init --model CatBoost --datasets wine
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from evoxfs.protocol import abs_corr, load_dataset, load_protocol, make_split, run_fs, shap_importance


def variants(stage, cfg, init, fitness):
    if stage == "init":
        return [dict(init=i, fitness=cfg["stage2_fitness"], ode=False) for i in cfg["init_strategies"]]
    if stage == "fitness":
        return [dict(init=init, fitness=f, ode=False) for f in cfg["fitness_functions"]]
    if stage == "deode":
        return [dict(init=init, fitness=fitness, ode=o) for o in (False, True)]
    raise ValueError(stage)


def one_run(split, cfg, model, params, shap_norm, corr, v, run, ckpt):
    path = os.path.join(ckpt, f"{split.name}__{v['init']}__{v['fitness']}__{'ODE' if v['ode'] else 'DE'}__{run}.pkl")
    if not os.path.exists(path):
        warnings.filterwarnings("ignore")
        out = run_fs(split, cfg, model, params, shap_norm, corr, v["init"], v["fitness"], v["ode"], run)
        pd.to_pickle(out, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["init", "fitness", "deode"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage1", default="results/protocol_v2/stage1")
    ap.add_argument("--init", default="I5")
    ap.add_argument("--fitness", default="F1")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--runs", type=int)
    ap.add_argument("--max-evals", type=int)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    cfg = load_protocol()
    if args.runs:
        cfg["n_runs"] = args.runs
    if args.max_evals:
        cfg["max_evals"] = args.max_evals
    out = args.out or f"results/protocol_v2/stage_{args.stage}"
    ckpt = os.path.join(out, "runs")
    os.makedirs(ckpt, exist_ok=True)
    chosen = pd.read_csv(os.path.join(args.stage1, "stage1_chosen_params.csv"))
    t0 = time.perf_counter()
    paths = []
    for name in args.datasets or cfg["datasets_low"]:
        row = chosen[(chosen.Dataset == name) & (chosen.Model == args.model)]
        assert len(row) == 1, f"no stage-1 parameters for {name} / {args.model}"
        params = json.loads(row.params.iloc[0])
        X, y = load_dataset(name, cfg["raw_dir"])
        split = make_split(name, X, y, cfg["test_size"], cfg["split_seed"])
        shap_norm = shap_importance(args.model, params, split, cfg["split_seed"])   # train part only
        corr = abs_corr(split.X_train)
        jobs = [(v, r) for v in variants(args.stage, cfg, args.init, args.fitness)
                for r in range(1, cfg["n_runs"] + 1)]
        paths += Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(one_run)(split, cfg, args.model, params, shap_norm, corr, v, r, ckpt) for v, r in jobs)
    parts = [pd.read_pickle(p) for p in paths]
    df = pd.DataFrame([p["row"] for p in parts]).assign(Model=args.model, Stage=args.stage)
    df.to_csv(os.path.join(out, f"stage_{args.stage}_runs.csv"), index=False)
    pd.to_pickle([{**{k: p["row"][k] for k in ("Dataset", "Run", "Init", "Fitness function", "Optimizer")},
                   "history": p["history"], "mask": np.asarray(p["mask"])} for p in parts],
                 os.path.join(out, f"stage_{args.stage}_histories.pkl"))
    print(f"{len(df)} runs in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
