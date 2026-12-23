"""How much of the accuracy comes from having seen neighbouring districts?

A random split puts districts from the same street grid in both training and test
data. This script also holds out whole one-degree map squares, so the model must
predict areas it has never seen.

Usage: python spatial_check.py [path/to/housing.csv]
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

from train_model import SEED, TARGET, URL, add_features, build


def map_squares(df, size=1.0):
    """Label each district with the map square (size in degrees) it falls in."""
    row = np.floor(df["latitude"] / size).astype(int).astype(str)
    col = np.floor(df["longitude"] / size).astype(int).astype(str)
    return row + "_" + col


def main(source):
    df = add_features(pd.read_csv(source))
    X, y, squares = df.drop(columns=TARGET), df[TARGET], map_squares(df)
    boosting = HistGradientBoostingRegressor(
        learning_rate=0.05, max_leaf_nodes=63, max_iter=1000, early_stopping=True, random_state=SEED)
    candidates = {
        "Baseline (mean price)": (DummyRegressor(), X),
        "Linear Regression": (LinearRegression(), X),
        "Gradient Boosting": (boosting, X),
        "Gradient Boosting, no coordinates": (boosting, X.drop(columns=["latitude", "longitude"])),
    }
    splits = {
        "random": (KFold(5, shuffle=True, random_state=SEED), None),
        "unseen_areas": (GroupKFold(5), squares),
    }
    report = {"map_squares": int(squares.nunique()), "rmse": {}}
    for name, (model, features) in candidates.items():
        report["rmse"][name] = {}
        for split, (cv, groups) in splits.items():
            scores = -cross_val_score(build(model, features), features, y, cv=cv, groups=groups,
                                      scoring="neg_root_mean_squared_error")
            report["rmse"][name][split] = {"mean": float(scores.mean()),
                                           "folds": [round(float(s)) for s in scores]}
    with open("spatial_check.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else URL)
