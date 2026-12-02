"""Fast checks of the v2 protocol building blocks (src/evoxfs/protocol.py)."""
import numpy as np

from evoxfs.protocol import (Fitness, init_population, load_protocol, make_split, roc_auc_macro,
                             scores)


def test_config_loads():
    cfg = load_protocol()
    assert set(cfg["init_strategies"]) == {"I1", "I2", "I3", "I4", "I5"}
    assert set(cfg["fitness_functions"]) == {"F1", "F2", "F3"}
    # common terms keep the same weight in every fitness function
    for term in ("error", "size"):
        assert len({w[term] for w in cfg["fitness_functions"].values()}) == 1


def test_init_population_composition():
    cfg = load_protocol()
    shap = np.linspace(1, 0.1, 10); shap /= shap.sum()
    for name, strat in cfg["init_strategies"].items():
        pop = init_population(strat, 20, shap, cfg, np.random.default_rng(0))
        assert pop.shape == (20, 10) and pop.min() >= 0 and pop.max() <= 1, name
    pop = init_population(cfg["init_strategies"]["I2"], 20, shap, cfg, np.random.default_rng(0))
    assert np.allclose(pop[10:], 1 - pop[:10])               # second half = opposites of the first
    pop = init_population(cfg["init_strategies"]["I3"], 20, shap, cfg, np.random.default_rng(0))
    shap_rows = pop[14:]                                      # 30% SHAP-guided
    assert (shap_rows[:, :3] >= 0.5).all() and (shap_rows[:, 3:] < 0.5).all()


def test_split_handles_singleton_class():
    rng = np.random.default_rng(0)
    X = rng.random((40, 3)); y = np.array([0] * 20 + [1] * 19 + [2])
    s = make_split("toy", X, y, 0.3, 42)
    assert len(s.y_train) + len(s.y_test) == 40
    assert s.X_train.min() >= 0 and s.X_train.max() <= 1


def test_metrics_and_auc():
    y = np.array([0, 0, 1, 1, 2, 2])
    out = scores(y, y)
    assert out["Macro-F1"] == 1 and out["Balanced acc"] == 1
    proba = np.eye(3)[y]
    assert roc_auc_macro(y, proba, np.array([0, 1, 2])) == 1.0


def test_shap_term_does_not_reward_size():
    """The v2 SHAP term is a mean: adding a weak feature must NOT lower the SHAP loss."""
    cfg = load_protocol()
    rng = np.random.default_rng(0)
    X = rng.random((60, 4)); y = (X[:, 0] > 0.5).astype(int)
    split = make_split("toy", X, y, 0.3, 42)
    shap = np.array([0.7, 0.1, 0.1, 0.1])
    fit = Fitness({"shap_loss": 1.0}, "XGBoost", {"n_estimators": 10}, split, shap,
                  np.zeros((4, 4)), cfg, seed=1)
    one, _ = fit(np.array([1, 0, 0, 0]))
    two, _ = fit(np.array([1, 1, 0, 0]))
    assert one < two
