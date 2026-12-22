"""Compare regression models on the California Housing dataset.

Usage: python train_model.py [path/to/housing.csv]
Without a path, the dataset is read from its public URL.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED = 42
URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
TARGET = "median_house_value"


def add_features(df):
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df


def build(model, X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    # Imputing and scaling sit inside the pipeline, so they learn from training folds only.
    preprocess = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["ocean_proximity"]),
    )
    return make_pipeline(preprocess, model)


def main(source):
    df = add_features(pd.read_csv(source))
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    models = {
        "Baseline (mean price)": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingRegressor(random_state=SEED),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_rmse = {}
    for name, model in models.items():
        scores = cross_val_score(build(model, X_train), X_train, y_train, cv=cv,
                                 scoring="neg_root_mean_squared_error")
        cv_rmse[name] = float(-scores.mean())

    best = min(cv_rmse, key=cv_rmse.get)
    pred = build(models[best], X_train).fit(X_train, y_train).predict(X_test)
    report = {
        "rows": len(df), "test_rows": len(X_test), "cv_rmse": cv_rmse, "best_model": best,
        "test": {
            "rmse": float(root_mean_squared_error(y_test, pred)),
            "mae": float(mean_absolute_error(y_test, pred)),
            "r2": float(r2_score(y_test, pred)),
        },
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else URL)
