# House Price Prediction

Predicts median house values in California districts, comparing five approaches with cross-validation.

## Results

The best model, Gradient Boosting, on a held-out test set of 4,128 districts:

| Metric | Value |
|---|---|
| RMSE | $46,260 |
| MAE | $30,579 |
| R² | 0.837 |

5-fold cross-validation on the training data:

| Model | RMSE |
|---|---|
| Baseline (mean price) | $115,617 |
| Decision Tree | $69,711 |
| Linear Regression | $67,859 |
| Random Forest | $50,299 |
| **Gradient Boosting** | **$47,016** |

The first version, in the notebook, used only four features and reached a test RMSE of about $72,700. This version adds location, housing age, size and ocean proximity.

## Method

- **Features:** all original columns, plus rooms per household, bedrooms per room and population per household.
- **Missing values:** 207 blank `total_bedrooms` values are filled with the median.
- **Leakage control:** imputing and scaling sit inside the pipeline, so they learn from training folds only.

## Run it

```sh
pip install -r requirements.txt
python train_model.py
```

The script reads the dataset (20,640 rows) from a [public copy](https://github.com/ageron/handson-ml2/tree/master/datasets/housing) and writes `metrics.json`.

## Files

| File | Contents |
|---|---|
| `train_model.py` | Features, model comparison and evaluation |
| `metrics.json` | Scores from the latest run |
| `House_Price_Prediction_Feature_Engineering.ipynb` | First version, with residual plots and XGBoost |

## Limitations

- The data comes from the 1990 census, so prices do not reflect today's market.
- Values are capped at $500,001, which affects 965 districts. The model cannot learn prices above that.
- Hyperparameters are the library defaults.
