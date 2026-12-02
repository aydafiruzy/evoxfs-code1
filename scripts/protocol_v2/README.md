# Protocol v2: the DE/ODE plan (December 2026)

Implements the four experiment stages of the professor's plan "Research Projects – DE/ODE",
journal paper part. The v1 pipeline (`configs/base.yaml`, `notebooks/run_experiment.ipynb`)
is untouched, so the October 2026 runs stay reproducible.

| Stage | Script | What is compared | What is fixed |
|---|---|---|---|
| 1 | `stage1_baselines.py` | XGBoost / LightGBM / CatBoost, library default vs Optuna-tuned, all features | split, seeds, metrics |
| 2 | `run_stage.py --stage init` | I1 random · I2 + random opposite · I3 + SHAP · I4 = I2 + I3 · I5 = I4 + SHAP opposite | classifier + params (stage 1), fitness F1, DE |
| 3 | `run_stage.py --stage fitness --init <best>` | F1 error + size · F2 + SHAP · F3 + redundancy | classifier, best init, DE |
| 4 | `run_stage.py --stage deode --init <best> --fitness <best>` | DE vs ODE (generation jumping) | classifier, best init, best fitness |

`pick_best.py` chooses the best variant of a stage from training-side numbers only
(highest mean CV Macro-F1; ties → fewer features → less time). `summarize.py` writes
`results/protocol_v2/summary.md` (Turkish tables, Friedman + Wilcoxon/Holm, Jaccard
stability, convergence figures).

All settings: `configs/protocol_v2.yaml`. Code: `src/evoxfs/protocol.py`.

## Protocol
- One fixed stratified 70/30 train/test split per dataset (`split_seed: 42`); the test part is
  used only for the final report. Run r uses seed r for the model and the optimiser.
- Tuning, fitness, SHAP and correlations use the training part only (5-fold stratified CV).
- Metrics: Macro-F1 (primary), balanced accuracy, ROC-AUC (macro one-vs-rest), accuracy, time.
- Fitness (lower is better), common terms keep the same weight in every function:
  `F = 0.9·(1 − CV Macro-F1) + 0.1·|S|/N [+ 0.1·(1 − SHAP_mean) [+ 0.1·AvgAbsCorr]]`.
  `SHAP_mean` = mean normalised SHAP of the selected features / max (v1 used a sum, which
  rewarded larger subsets). SHAP comes from the stage-1 classifier, on the training part.
- Optimiser: DE/rand/1/bin, F = 0.5, CR = 0.9, NP = 20, 1000 fitness evaluations (opposites
  included); ODE adds opposition jumping with Jr = 0.3. Self-adaptive F/CR is kept for the
  conference paper.

## Run (Wine only, as of 2026-12-02)
```bash
pip install -e . optuna
python scripts/protocol_v2/stage1_baselines.py
python scripts/protocol_v2/run_stage.py --stage init --model XGBoost
python scripts/protocol_v2/run_stage.py --stage fitness --model XGBoost --init <best init>
python scripts/protocol_v2/run_stage.py --stage deode --model XGBoost --init <best init> --fitness <best fitness>
python scripts/protocol_v2/summarize.py
```
Wine on 4 cores: stage 1 about 3 minutes, stages 2–4 about 2.5 hours. More datasets:
`datasets_low` in `configs/protocol_v2.yaml` (the full list is in `all_low_dim`).
