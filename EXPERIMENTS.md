# Experiment log

One row per experiment. Newest at the top.
- **Code version**: the git tag or the first 7 characters of the commit (`git log -1 --format=%h`).
- **Results**: the folder on Google Drive (`MyDrive/EvoXFS_results/...`).

| Date | Dataset | Code version | What changed | Main result (NP = 20) | Results |
|---|---|---|---|---|---|
| 2026-12-02 | Wine | protocol v2 (`scripts/protocol_v2`) | DE/ODE plan stages 1-4: Optuna tuning, I1-I5, F1-F3, DE vs ODE; XGBoost fixed, NP 20, 1000 evals, 30 runs, 70/30 split | XGBoost tuned chosen (CV Macro-F1 0.985); I4 chosen (no init difference significant); F2 best on test (Macro-F1 0.968 vs 0.949, p=0.007, fewer features) but rule picked F1; DE = ODE | `results/protocol_v2/summary.md` (in git) |
| 2026-11-16 | 11 UCI sets of MI-MPODE (Yu et al., ESWA 2025) | `scripts/paper_mimpode` | KNN wrapper, paper protocol (NP 10, 1000 evals, alpha 0.95, 70/30, 30 runs) + full-feature XGB/LGBM/CatBoost/KNN | EvoX-FS (KNN) beats our DE on test acc in 8/11, fewer features in 11/11; paper's accuracies look like in-search accuracies (see summary) | `results/paper_mimpode/summary.md` (in git) |
| 2026-10-18 | Sonar | `v1.0` (original notebook) | first full run + extra experiments | EvoX-FS F1 0.869 with 30.5/60 features; all features 0.904 | `checkpoints_sonar_83d5d3c3e1`, `checkpoints_sonar_extra_89949cfeda` |
| 2026-10-17 | Breast Cancer | `v1.0` (original notebook) | first full run + extra experiments | EvoX-FS F1 0.956 with 20.6/30 features; all features 0.959 | `checkpoints_breast_cancer_48e3e8305e`, `checkpoints_breast_cancer_extra_a889b1a812` |
| 2026-10-16 | Wine | `v1.0` (original notebook) | first full run + extra experiments | EvoX-FS F1 1.000 with 8.7/13 features; all features 1.000 | `checkpoints_wine_8cbac0018b`, `checkpoints_wine_extra_628ed52522` |

## Planned

- [ ] `v1.1`: SHAP term as the **mean** SHAP of the selected features (now: sum, rewards large subsets).
- [ ] `v1.1`: Classic DE baseline with common weights (error 0.9, size 0.1).
- [ ] Add a harder / high-dimensional dataset (e.g. Ionosphere, a microarray set).
