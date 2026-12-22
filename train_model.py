"""Compare regression models on the California Housing dataset.

Usage: python train_model.py [path/to/housing.csv]
Without a path, the dataset is read from its public URL.
"""
import json
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
TARGET = "median_house_value"
CAP = 500_001  # the census file cuts off higher values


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


def feature_importance(pipeline, X, y):
    """Rise in RMSE (dollars) when one column is shuffled, on the test set."""
    result = permutation_importance(pipeline, X, y, n_repeats=5, random_state=SEED,
                                    scoring="neg_root_mean_squared_error")
    order = np.argsort(result.importances_mean)[::-1]
    return {X.columns[i]: float(result.importances_mean[i]) for i in order}


def save_chart(y_true, pred, importance, path="results.png"):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    left.scatter(y_true / 1000, pred / 1000, s=8, alpha=0.3, color="#1d4ed8", linewidths=0)
    left.plot([0, 550], [0, 550], color="#c2410c", linestyle="--", label="Perfect prediction")
    left.set(xlabel="Actual value ($1,000)", ylabel="Predicted value ($1,000)",
             title="Predicted and actual values on the test set")
    left.legend(frameon=False, loc="upper left")
    items = list(importance.items())[::-1]
    right.barh([name for name, _ in items], [value / 1000 for _, value in items], color="#1d4ed8")
    right.set(xlabel="Rise in RMSE when the column is shuffled ($1,000)", title="Feature importance")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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

    # Tune gradient boosting on the training data; early stopping picks the number of trees.
    search = GridSearchCV(
        build(HistGradientBoostingRegressor(max_iter=1000, random_state=SEED), X_train),
        {"histgradientboostingregressor__learning_rate": [0.05, 0.1],
         "histgradientboostingregressor__max_leaf_nodes": [31, 63]},
        cv=cv, scoring="neg_root_mean_squared_error", refit=False)
    search.fit(X_train, y_train)
    settings = {k.split("__")[1]: v for k, v in search.best_params_.items()}
    tuned = "Gradient Boosting (tuned)"
    models[tuned] = HistGradientBoostingRegressor(max_iter=1000, random_state=SEED, **settings)
    cv_rmse[tuned] = float(-search.best_score_)

    best = min(cv_rmse, key=cv_rmse.get)
    final = build(models[best], X_train).fit(X_train, y_train)
    pred = final.predict(X_test)
    importance = feature_importance(final, X_test, y_test)
    save_chart(y_test, pred, importance)
    uncapped = y_test < CAP
    report = {
        "rows": len(df), "test_rows": len(X_test), "cv_rmse": cv_rmse, "best_model": best,
        "tuned_settings": settings,
        "test": {
            "rmse": float(root_mean_squared_error(y_test, pred)),
            "mae": float(mean_absolute_error(y_test, pred)),
            "r2": float(r2_score(y_test, pred)),
            "rmse_below_cap": float(root_mean_squared_error(y_test[uncapped], pred[uncapped])),
        },
        "feature_importance": importance,
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else URL)
