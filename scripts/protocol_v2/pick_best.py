"""Pick the best variant of a finished stage, using TRAINING-side information only.

Rule (fixed before looking at test results):
  1. highest mean CV Macro-F1 on the training part (the quantity the search optimises);
  2. if two variants are within `tol` of each other, the smaller mean selected ratio wins;
  3. if still tied, the lower mean search time wins.
The test metrics are reported, never used for the choice.

  python scripts/protocol_v2/pick_best.py results/protocol_v2/stage_init/stage_init_runs.csv Init
"""
import sys

import pandas as pd


def pick(csv: str, column: str, tol: float = 0.001) -> str:
    df = pd.read_csv(csv)
    g = df.groupby(column).agg(cv=("CV Macro-F1 (train)", "mean"), ratio=("Selected ratio", "mean"),
                               time=("Search time (s)", "mean"))
    top = g[g.cv >= g.cv.max() - tol]
    return top.sort_values(["ratio", "time"]).index[0]


if __name__ == "__main__":
    print(pick(sys.argv[1], sys.argv[2]))
