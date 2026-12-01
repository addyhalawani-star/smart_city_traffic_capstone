# Task 3: Deep Learning with Explainability

## Forecasting setup
The target is traffic volume at the next hourly timestamp, predicted from the preceding 24 hourly observations. Rows sharing a timestamp were consolidated with the mean traffic volume so repeated measurements are not summed. Windows crossing any missing-hour gap were excluded.

The input contained 48,187 rows and 48,187 rows with valid timestamps and traffic. Consolidation produced 40,575 distinct timestamps, combining 7,612 repeated rows. From 40,551 possible 24-hour-history windows, 28,871 were continuous and 11,680 were skipped because of gaps.
Targets were split chronologically into 20,209 training, 4,331 validation, and 4,331 test windows. The StandardScaler was fit only on hourly observations through 2017-09-13T21:00:00+00:00 (the training cutoff). The one-layer, 32-unit CPU LSTM used validation-loss early stopping and selected epoch 33 (scaled validation MSE 0.024345).

## Held-out test results
All models were scored on the same chronological test targets. The persistence baseline predicts that the next hour equals the last observed hour.

| Model | MAE | RMSE |
|---|---:|---:|
| LSTM | 182.005 | 260.594 |
| Persistence baseline | 584.520 | 812.334 |
| Random forest | 140.319 | 215.579 |

The LSTM beat the persistence baseline on both MAE and RMSE.

## TreeSHAP findings
TreeSHAP was applied to the random forest model only, using a reproducible sample of 256 held-out test windows. It does not explain the LSTM. Mean absolute SHAP values rank the following hourly lags as the strongest contributors to the tree model's forecasts:
1. 1-hour lag (mean absolute SHAP value 1331.159).
2. 20-hour lag (mean absolute SHAP value 227.631).
3. 24-hour lag (mean absolute SHAP value 221.279).
4. 5-hour lag (mean absolute SHAP value 100.624).
5. 23-hour lag (mean absolute SHAP value 63.498).

![Actual versus predicted traffic](../charts/deep_learning_actual_vs_predicted.png)

![TreeSHAP summary for the random forest model](../charts/deep_learning_tree_shap_summary.png)

## Limitations and run instructions
This is univariate historical forecasting: it uses traffic volume only, not weather, incidents, road locations, or live conditions. Missing-hour gaps reduce the available examples, and performance on this historical chronological holdout may not generalize to other periods or locations. SHAP attributions describe the fitted random forest and are not causal explanations. The persistence baseline is intentionally simple; the tree model is a non-neural comparator, not an additional deep-learning model.

Tested in the workspace Python 3.14 environment with CPU execution. Install Task 3 dependencies with `python -m pip install -r capstone_part3/requirements_deep_learning.txt`, then run `python capstone_part3/deep_learning.py` from the repository root. No separate compatible interpreter is required.
