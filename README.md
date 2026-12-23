# House Price Prediction

[![tests](https://github.com/ismail-hasan-tanjer/house-price-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/ismail-hasan-tanjer/house-price-prediction/actions/workflows/tests.yml)

Predicts median house values in California districts, comparing five approaches with cross-validation.

## Results

The best model, a tuned Gradient Boosting, on a held-out test set of 4,128 districts:

| Metric | Value |
|---|---|
| RMSE | $44,497 |
| MAE | $29,129 |
| R² | 0.849 |

5-fold cross-validation on the training data:

| Model | RMSE |
|---|---|
| Baseline (mean price) | $115,617 |
| Decision Tree | $69,711 |
| Linear Regression | $67,859 |
| Random Forest | $50,299 |
| Gradient Boosting | $47,016 |
| **Gradient Boosting (tuned)** | **$45,946** |

![Predicted and actual values on the test set, and feature importance](results.png)

Location and income matter most: shuffling latitude, longitude or median income adds about $40,000 to the error each. Among the engineered features, people per household is the most useful, while the raw room and population counts add almost nothing on top of the ratios.

### Does it work in areas it has never seen?

Partly. A random split puts neighbouring districts in both training and test data, so the model can lean on prices next door. `spatial_check.py` repeats 5-fold cross-validation on the whole dataset, this time holding out complete one-degree map squares:

| Model | RMSE, random split | RMSE, unseen areas |
|---|---|---|
| Baseline (mean price) | $115,394 | $116,981 |
| Linear Regression | $68,162 | $70,586 |
| Gradient Boosting without coordinates | $57,886 | $61,306 |
| **Gradient Boosting** | **$44,853** | **$59,341** |

In a new area the error of the best model rises by about a third, and it ranges from $50,244 to $75,787 between folds. Most of the benefit of latitude and longitude disappears. The $44,497 above is therefore the error to expect for districts surrounded by known ones, not for a new region.

The first version, in the notebook, used only four features and reached a test RMSE of about $72,700. This version adds location, housing age, size and ocean proximity.

## Method

- **Features:** all original columns, plus rooms per household, bedrooms per room and population per household.
- **Missing values:** 207 blank `total_bedrooms` values are filled with the median.
- **Tuning:** a small grid over learning rate and tree size, scored by cross-validation on the training data.
- **Leakage control:** imputing and scaling sit inside the pipeline, so they learn from training folds only.

## Run it

```sh
pip install -r requirements.txt
python train_model.py
python spatial_check.py
python -m unittest
```

The script reads the dataset (20,640 rows) from a [public copy](https://github.com/ageron/handson-ml2/tree/master/datasets/housing) and writes `metrics.json` and `results.png`. It takes about three minutes on a laptop.

## Files

| File | Contents |
|---|---|
| `train_model.py` | Features, model comparison and evaluation |
| `spatial_check.py`, `spatial_check.json` | Test on unseen areas, and its scores |
| `test_project.py` | Unit tests, run on every push |
| `metrics.json`, `results.png` | Scores and chart from the latest run |
| `House_Price_Prediction_Feature_Engineering.ipynb` | First version, with residual plots and XGBoost |

## Limitations

- The data comes from the 1990 census, so prices do not reflect today's market.
- Values are capped at $500,001, which affects 965 districts. The model cannot learn prices above that. Without the capped districts, the test RMSE is $41,145.
- The tuning grid covers four settings only.
