# Task 4: MLflow Experiment Tracking

## Why MLflow
MLflow provides a searchable local experiment history for model parameters, evaluation metrics, and provenance. A local SQLite backend keeps this comparison usable without a hosted tracking service.

## Implementation
The experiment **I-94 Next-Hour Traffic Forecasting** contains one run each for the persistence baseline, LSTM, and random forest. The runs import metrics from the completed Task 3 evaluation at `fa548e38f7f7d0f63c792c61930fb1f856eaa1d1`; no models were retrained. Each run records its model settings, test MAE/RMSE, source commit, and imported-metrics provenance. Model and scaler artifacts are referenced by repository path in tags rather than copied into the MLflow artifact store. Tracking data is stored locally in `capstone_part3/mlflow.db`.

## Comparison
| Model | Test MAE | Test RMSE | Run ID |
|---|---:|---:|---|
| Persistence baseline | 584.520 | 812.334 | `c9af4bb3355c46b4ad2d9650a94b8c37` |
| LSTM | 182.005 | 260.594 | `9fb85b989069497f8f1ee5d4fe9b389d` |
| Random forest | 140.319 | 215.579 | `3500533a660041d28e812125105f20cf` |

Random forest had the lowest errors: its MAE was 41.686 lower and its RMSE 45.016 lower than the LSTM. The LSTM substantially outperformed the persistence baseline (MAE 402.515 lower; RMSE 551.740 lower). This comparison reflects the saved Task 3 test split only.

## Reproduce and open in Codespaces
From the repository root, install the tracking dependency and import the committed Task 3 results:

```bash
python -m pip install -r capstone_part3/requirements_tracking.txt
python capstone_part3/experiment_tracking.py
```

Start the local UI, then open the forwarded port 5000 from the Codespaces Ports panel:

```bash
mlflow ui --backend-store-uri sqlite:///capstone_part3/mlflow.db --host 0.0.0.0 --port 5000
```

Alternatively, from a Codespaces terminal with `CODESPACE_NAME` set, open the forwarded URL:

```bash
"$BROWSER" "https://${CODESPACE_NAME}-5000.app.github.dev"
```

## Limitations
This is a tracking/import exercise, not a new evaluation: all scores come from one historical chronological holdout and have not been independently recomputed. The baseline, neural model, and tree model have different complexity; this table compares predictive errors but does not estimate statistical significance. Repository-path tags do not package the model files, so the referenced paths must exist in the same repository checkout. The local SQLite store is not a shared or backed-up tracking server.
