"""Experimental protocol v2: the professor's DE/ODE plan (December 2026).

The v1 code (config.py, data.py, fitness.py, experiment.py) is left unchanged so
that the October 2026 runs stay reproducible. This module adds what the plan asks:

  Stage 1  full-feature baselines + hyperparameter tuning, Macro-F1 primary
  Stage 2  initialisation strategies I1..I5   (fitness fixed to F1)
  Stage 3  fitness functions F1..F3            (best init)
  Stage 4  DE vs ODE                            (best init + best fitness)

Common rules (configs/protocol_v2.yaml):
  - one fixed stratified train/test split per dataset (`split_seed`), the test
    part is used ONLY for the final report;
  - tuning, fitness, SHAP and correlations use the training part only;
  - run r uses seed r (model / optimiser randomness), r = 1..n_runs;
  - metrics: Macro-F1 (primary), balanced accuracy, ROC-AUC (macro OvR), accuracy.
"""
from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from .models import make_model
from .uci_paper import EXTRA_UCI_IDS, UCI_IDS, download_all, load_uci

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "protocol_v2.yaml"
MODELS = ["XGBoost", "LightGBM", "CatBoost"]


def load_protocol(path: str | os.PathLike = CONFIG, **overrides) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.update(overrides)
    for space in cfg["search_spaces"].values():
        for p, v in space.items():
            space[p] = tuple(v)
    for name, r in cfg["init_strategies"].items():
        assert abs(sum(r.values()) - 1) < 1e-9, f"{name} ratios must sum to 1"
        assert r.get("opp_random", 0) <= r.get("random", 0) + 1e-9, f"{name}: more opposites than randoms"
        assert r.get("opp_shap", 0) <= r.get("shap", 0) + 1e-9, f"{name}: more SHAP opposites than SHAP"
    return cfg


# ----------------------------------------------------------------- data
def load_dataset(name: str, raw_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """'wine' / 'breast_cancer' from scikit-learn, every other name from the UCI loader."""
    if name == "wine":
        d = load_wine()
        return d.data.astype(float), d.target
    if name == "breast_cancer":
        d = load_breast_cancer()
        return d.data.astype(float), d.target
    if name not in UCI_IDS and name not in EXTRA_UCI_IDS:
        raise ValueError(f"Unknown dataset: {name}")
    try:
        return load_uci(name, raw_dir)
    except FileNotFoundError:
        download_all(raw_dir, [name])
        return load_uci(name, raw_dir)


@dataclass
class Split:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    classes: np.ndarray = field(init=False)

    def __post_init__(self):
        self.classes = np.unique(np.concatenate([self.y_train, self.y_test]))

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]


def make_split(name: str, X: np.ndarray, y: np.ndarray, test_size: float, seed: int) -> Split:
    """Stratified split; classes with < 2 samples are pooled (or put with the largest class).

    Features are min-max scaled with the training part (harmless for trees, needed for
    distance-based classifiers such as the KNN of the MI-MPODE comparison).
    """
    counts = np.bincount(y)
    rare = counts[y] < 2
    strata = np.where(rare, -1 if rare.sum() >= 2 else counts.argmax(), y)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(sss.split(np.zeros(len(y)), strata))
    scaler = MinMaxScaler().fit(X[tr])
    return Split(name, scaler.transform(X[tr]), scaler.transform(X[te]), y[tr], y[te])


def cv_folds(y: np.ndarray, n_splits: int, seed: int):
    with warnings.catch_warnings():  # classes smaller than n_splits only trigger a warning
        warnings.simplefilter("ignore")
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


# ----------------------------------------------------------------- models + metrics
def fit_predict(model_name: str, params: dict, seed: int, X_tr, y_tr, X_te):
    """Fit and predict with labels re-encoded to 0..K-1 (a class may be absent from a fold).

    Returns (pred, proba, classes_seen) with pred in the original labels.
    """
    enc = LabelEncoder().fit(y_tr)
    yk = enc.transform(y_tr)
    if len(enc.classes_) == 1:  # degenerate fold: predict the only class
        return np.full(len(X_te), enc.classes_[0]), np.ones((len(X_te), 1)), enc.classes_
    model = make_model(model_name, params, seed).fit(X_tr, yk)
    pred = enc.inverse_transform(np.asarray(model.predict(X_te)).reshape(-1).astype(int))
    return pred, model.predict_proba(X_te), enc.classes_


def roc_auc_macro(y_true, proba, classes_seen) -> float:
    """Binary AUC, or macro one-vs-rest AUC over the classes present in y_true and in training."""
    try:
        if len(classes_seen) == 2:
            return float(roc_auc_score(y_true == classes_seen[1], proba[:, 1]))
        aucs = [roc_auc_score(y_true == c, proba[:, k]) for k, c in enumerate(classes_seen)
                if 0 < (y_true == c).sum() < len(y_true)]
        return float(np.mean(aucs)) if aucs else float("nan")
    except ValueError:
        return float("nan")


def scores(y_true, pred, proba=None, classes_seen=None) -> dict:
    out = {"Macro-F1": f1_score(y_true, pred, average="macro", zero_division=0),
           "Balanced acc": balanced_accuracy_score(y_true, pred),
           "Accuracy": accuracy_score(y_true, pred)}
    if proba is not None:
        out["ROC-AUC"] = roc_auc_macro(np.asarray(y_true), proba, classes_seen)
    return out


def cv_macro_f1(model_name, params, seed, X, y, folds) -> np.ndarray:
    """Macro-F1 of each CV fold (training data only)."""
    out = []
    for tr, va in folds:
        pred, _, _ = fit_predict(model_name, params, seed, X[tr], y[tr], X[va])
        out.append(f1_score(y[va], pred, average="macro", zero_division=0))
    return np.asarray(out)


def test_report(model_name, params, seed, split: Split, mask=None) -> dict:
    idx = slice(None) if mask is None else np.flatnonzero(mask)
    t = time.perf_counter()
    pred, proba, seen = fit_predict(model_name, params, seed, split.X_train[:, idx],
                                    split.y_train, split.X_test[:, idx])
    return {**scores(split.y_test, pred, proba, seen), "Fit time (s)": time.perf_counter() - t}


# ----------------------------------------------------------------- stage 1: tuning
def tune_model(model_name: str, split: Split, cfg: dict, timeout: float | None = None) -> dict:
    """Optuna TPE search on the training part; objective = mean CV Macro-F1.

    The library default is scored on the same folds; the tuned parameters are kept
    only if their CV mean is higher (otherwise the default is kept).
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t_cfg = cfg["tuning"]
    folds = cv_folds(split.y_train, t_cfg["cv_folds"], cfg["split_seed"])
    X, y, seed = split.X_train, split.y_train, cfg["split_seed"]
    fixed = cfg["fixed_params"].get(model_name, {})
    space = cfg["search_spaces"][model_name]

    t0 = time.perf_counter()
    default_scores = cv_macro_f1(model_name, dict(fixed), seed, X, y, folds)
    default_time = time.perf_counter() - t0
    trials = [{"Trial": 0, "Option": "Default", "CV Macro-F1": default_scores.mean(),
               "CV std": default_scores.std(), "Time (s)": default_time, "params": dict(fixed)}]

    def objective(trial):
        params = dict(fixed)
        for p, (kind, low, high, log) in space.items():
            params[p] = (trial.suggest_int(p, low, high, log=log) if kind == "int"
                         else trial.suggest_float(p, low, high, log=log))
        t = time.perf_counter()
        s = cv_macro_f1(model_name, params, seed, X, y, folds)
        trials.append({"Trial": trial.number + 1, "Option": "Optuna", "CV Macro-F1": s.mean(),
                       "CV std": s.std(), "Time (s)": time.perf_counter() - t, "params": params})
        return s.mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=cfg["split_seed"]))
    study.optimize(objective, n_trials=t_cfg["n_trials"], timeout=timeout)
    df = pd.DataFrame(trials)
    best = df.loc[df["CV Macro-F1"].idxmax()]
    return {"trials": df, "chosen": best, "tuning_time": time.perf_counter() - t0}


# ----------------------------------------------------------------- SHAP + correlation (train only)
def shap_importance(model_name: str, params: dict, split: Split, seed: int) -> np.ndarray:
    """Mean |SHAP| of the chosen classifier on the training part, normalised to sum to 1."""
    import shap
    enc = LabelEncoder().fit(split.y_train)
    model = make_model(model_name, params, seed).fit(split.X_train, enc.transform(split.y_train))
    values = shap.TreeExplainer(model).shap_values(split.X_train)
    if isinstance(values, list):                      # one (samples x features) array per class
        arr = np.mean([np.abs(np.asarray(v, dtype=float)) for v in values], axis=0)
    else:
        arr = np.abs(np.asarray(values, dtype=float))
        if arr.ndim == 3:                             # (samples, features, classes) or (samples, classes, features)
            arr = arr.mean(axis=2) if arr.shape[1] == split.n_features else arr.mean(axis=1)
    imp = arr.mean(axis=0)
    return imp / imp.sum() if imp.sum() > 0 else np.full(split.n_features, 1 / split.n_features)


def abs_corr(X: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
    np.fill_diagonal(c, 0.0)
    return c


# ----------------------------------------------------------------- stages 2-4: init + fitness
def init_population(strategy: dict, pop_size: int, shap_norm: np.ndarray, cfg: dict, rng) -> np.ndarray:
    """Continuous genes in [0, 1], gene >= 0.5 -> feature selected.

    strategy = fractions of {random, opp_random, shap, opp_shap}; the opposite of x is 1 - x.
    SHAP-guided: the top `shap_top_ratio` features get genes in [0.5, 1], the others in [0, 0.5).
    Rounding leftovers go to the random part, so every strategy has exactly pop_size members.
    """
    n = len(shap_norm)
    counts = {k: int(round(strategy.get(k, 0.0) * pop_size)) for k in ("opp_random", "shap", "opp_shap")}
    counts["random"] = pop_size - sum(counts.values())
    k_top = max(1, int(np.ceil(cfg["shap_top_ratio"] * n)))
    top = np.argsort(-shap_norm)[:k_top]
    rand = rng.random((counts["random"], n))
    shap_part = rng.uniform(0.0, 0.5, (counts["shap"], n))
    shap_part[:, top] = rng.uniform(0.5, 1.0, (counts["shap"], k_top))
    return np.vstack([rand, 1.0 - rand[:counts["opp_random"]],
                      shap_part, 1.0 - shap_part[:counts["opp_shap"]]])


class Fitness:
    """F = w_error*(1 - CV Macro-F1) + w_size*|S|/N [+ w_shap*(1 - SHAP_mean) [+ w_red*AvgAbsCorr]].

    SHAP_mean = mean normalised SHAP of the selected features / max normalised SHAP (0..1).
    Unlike v1 (a SUM), the mean does not reward larger subsets.
    """

    def __init__(self, weights: dict, model_name: str, params: dict, split: Split,
                 shap_norm: np.ndarray, corr: np.ndarray, cfg: dict, seed: int):
        self.w, self.model, self.params, self.seed = weights, model_name, params, seed
        self.X, self.y = split.X_train, split.y_train
        self.folds = cv_folds(self.y, cfg["fitness_cv_folds"], seed)
        self.shap_rel = shap_norm / shap_norm.max()
        self.corr, self.n = corr, split.n_features
        self.cache, self.threshold = {}, cfg["threshold"]

    def __call__(self, vec):
        idx = np.flatnonzero(np.asarray(vec) >= self.threshold)
        if idx.size == 0:
            return 1.0e6, {"cv_f1": 0.0, "shap_mean": 0.0, "avg_corr": 0.0}
        key = idx.tobytes()
        if key not in self.cache:
            self.cache[key] = float(cv_macro_f1(self.model, self.params, self.seed,
                                                self.X[:, idx], self.y, self.folds).mean())
        f1 = self.cache[key]
        shap_mean = float(self.shap_rel[idx].mean())
        avg_corr = float(self.corr[np.ix_(idx, idx)][np.triu_indices(idx.size, 1)].mean()) if idx.size > 1 else 0.0
        terms = {"error": 1 - f1, "size": idx.size / self.n, "shap_loss": 1 - shap_mean, "redundancy": avg_corr}
        value = sum(self.w.get(k, 0.0) * v for k, v in terms.items())
        return float(value), {"cv_f1": f1, "shap_mean": shap_mean, "avg_corr": avg_corr}


def run_fs(split: Split, cfg: dict, model_name: str, params: dict, shap_norm: np.ndarray,
           corr: np.ndarray, init: str, fitness: str, ode: bool, run: int) -> dict:
    """One feature-selection run (stages 2-4). Returns one result row (dict) + its history."""
    from types import SimpleNamespace

    from .de import switchable_de
    de_cfg = {k: cfg[k] for k in ("max_evals", "threshold", "F_fixed", "CR_fixed", "jump_rate",
                                  "F_low", "F_up", "degenerate_tau")}
    ctx = SimpleNamespace(cfg=de_cfg, n_features=split.n_features, shap_norm=shap_norm)
    fit = Fitness(cfg["fitness_functions"][fitness], model_name, params, split, shap_norm, corr, cfg, run)
    start = init_population(cfg["init_strategies"][init], cfg["pop_size"], shap_norm, cfg,
                            np.random.default_rng([run, 1]))
    init_details = [fit(v)[1] for v in start]           # cached: costs no extra model fits
    res = switchable_de(ctx, fit, init, obl=ode, adaptive=False, pop_size=cfg["pop_size"],
                        seed=run, population=start)
    mask = res["mask"] if res["mask"].any() else np.ones(split.n_features, bool)
    test = test_report(model_name, params, run, split, mask)
    best0 = int(np.argmin(res["init_fitness"]))
    row = {"Dataset": split.name, "Run": run, "Init": init, "Fitness function": fitness,
           "Optimizer": "ODE" if ode else "DE", "Features": split.n_features,
           "Selected": int(mask.sum()), "Selected ratio": mask.mean(), **test,
           "CV Macro-F1 (train)": res["details"]["cv_f1"], "Fitness": res["fitness"],
           "Init best fitness": float(res["init_fitness"][best0]),
           "Init mean fitness": float(np.mean(res["init_fitness"])),
           "Init best CV Macro-F1": float(max(d["cv_f1"] for d in init_details)),
           "Init mean selected ratio": float(np.mean([(v >= cfg["threshold"]).mean() for v in start])),
           "Evaluations": res["n_evals"], "Generations": res["generations"], "OBL kept": res["obl_kept"],
           "Search time (s)": res["search_time"]}
    return {"row": row, "history": res["history"], "mask": mask}
