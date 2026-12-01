# Smart City Traffic Intelligence: Final Capstone Report

## Executive summary

This capstone combines descriptive and SQL analysis, an end-to-end Python pipeline, supervised and unsupervised learning, next-hour forecasting, local experiment tracking, travel-window recommendations, API serving, drift monitoring, and an evidence-based fairness review.

The central operational findings are:

- Linear regression produced MAE 649.358 and R-squared 0.8001; random forest regression produced MAE 255.595 and R-squared 0.9491.
- The accident-risk classifier, using a derived proxy rather than observed crashes, produced 98.42% accuracy and 0.9973 ROC-AUC for random forest classification, against 76.64% accuracy and 0.9364 ROC-AUC for logistic regression.
- K-Means with K=3 achieved silhouette 0.3314 and the Ward comparison score was 0.2848; K-Means scored 0.3334 on the same 2,000-row comparison sample.
- The next-hour random forest achieved MAE 140.319 and RMSE 215.579 on 4,331 test forecasts. It outperformed the LSTM (182.005 MAE; 260.594 RMSE) and persistence baseline (584.520 MAE; 812.334 RMSE).
- Task 5 found 10:00-11:00 as the rainy weekday recommendation and 07:00-08:00 as the weekend recommendation for 07:00-11:00.
- Task 6 validated a live forecast of 4,717.795 vehicles/hour and measured drift PSI of 0.0298 (PASS) for a normal batch and 3.8637 (ALERT) for a batch shifted upward by 2,000 vehicles/hour.

The source is historical and the repository does not identify a direction or corridor field. I-94 and westbound references in the operational tools describe the intended use case, not verified direction-specific coverage.

## Part 1: Data analytics

Part 1 used the original Metro Interstate data and SQL/Python analyses for annual trends, descriptive statistics, holiday-temperature effects, and probability analysis.

Saved evidence includes:

- [Annual traffic results](../part1_data_analytics/annual_traffic_results.csv)
- [Annual traffic SQL](../part1_data_analytics/annual_traffic.sql)
- [Descriptive statistics](../part1_data_analytics/descriptive_statistics_results.csv)
- [Holiday-temperature results](../part1_data_analytics/holiday_temperature_results.csv)
- [Probability results](../part1_data_analytics/probability_results.csv)
- [Power BI dashboard](../part1_data_analytics/smart_City_traffic_Dashboard.pbix)
- [SQLite traffic database](../data/traffic.db)

Descriptive statistics show mean traffic volume 3,259.818 and median 3,380. The annual result file records 48,204 source records, with repeated timestamp observations and incomplete annual-hour coverage. These findings establish that duplicate timestamps and incomplete hourly coverage must be handled explicitly in later tasks.

## Part 2: Data pipeline and visualization

Part 2 cleaned the source, engineered time/weather features, generated congestion labels, and produced the processed dataset and six dashboard charts.

Evidence:

- [Part 2 README and methodology](../capstone_part2/README.md)
- [Pipeline entry point](../capstone_part2/pipeline.py)
- [Data pipeline](../capstone_part2/data_pipeline.py)
- [Feature engineering](../capstone_part2/feature_engineering.py)
- [Processed data](../capstone_part2/processed_traffic.csv)
- [Six visualizations](../capstone_part2/charts)
- [Sample pipeline log](../capstone_part2/pipeline.log)

The pipeline produced 48,187 processed rows. The project log shows it removed or handled missing values and generated 34 engineered columns. The reusable analysis convention is 24-hour lag forecasting, timestamp consolidation, chronological splitting, and separate Task 1 and Task 3 congestion/forecast targets.

## Part 3

### Task 1: Supervised learning

Task 1 compares regression and classification models. Random forest regression (MAE 255.595; R-squared 0.9491) materially outperformed linear regression (MAE 649.358; R-squared 0.8001). The random forest classifier (accuracy 0.9842; precision 0.8822; recall 0.9695; F1 0.9238; ROC-AUC 0.9973) outperformed logistic regression (accuracy 0.7664; precision 0.7676; recall 0.7674; F1 0.7674; ROC-AUC 0.9364).

The accident-risk proxy is rule-based, not observed accident data. Task 1 first derives traffic congestion as Low <= q25, Medium <= q50, High <= q75, and Severe > q75 using training-only quartiles. It then sets `high_risk=1` only when congestion is High or Severe and the textual weather description contains a selected severe-weather term or low-visibility term. Severe terms include thunderstorm, tornado, hurricane, blizzard, heavy snow, heavy rain, freezing rain, and ice storm; low-visibility terms include fog, mist, haze, smoke, dust, sand, and "low visibility".

This means a classifier score measures agreement with a manually constructed weather/congestion rule. It does not establish real-world accident probability or causation.

See [supervised learning](supervised_learning.py), [metrics](results/model_metrics.csv), [feature definitions](results/feature_definitions_and_thresholds.json), and [actual-versus-predicted chart](charts/linear_regression_actual_vs_predicted.png).

### Task 2: Unsupervised learning

Task 2 retained K-Means and hierarchical clustering and added association-rule mining. The Task 1 threshold boundaries are reused at 1,186, 3,377, and 4,939 vehicles. K-Means K=3 achieved silhouette 0.3314; K-Means separated the comparison sample at 0.3334 versus 0.2848 for Ward hierarchical clustering.

The three K-Means profiles had mean traffic 3,167.4 at 19.9 hours, 893.3 at 3.0 hours, and 4,984.3 at 11.1 hours. The association rules mined 147 rules with at least 1% joint support. The strongest top rule was afternoon/weekend/Clouds predicting High congestion, with 84.3% confidence, 2.0% support, and lift 3.352.

See [unsupervised learning](unsupervised_learning.py), [association rules](results/association_rules.csv), [insights](results/unsupervised_insights.md), [K-Means elbow](charts/kmeans_elbow.png), [K-Means silhouette](charts/kmeans_silhouette.png), [K-Means PCA](charts/kmeans_pca_clusters.png), [hierarchical dendrogram](charts/hierarchical_dendrogram.png), and [hierarchical PCA](charts/hierarchical_pca_clusters.png).

### Task 3: Deep learning forecasting

Task 3 is distinct from Task 1 regression. It predicts the next hourly traffic volume from exactly the previous 24 hourly observations. Duplicate timestamps were averaged rather than summed, and windows crossing missing-hour gaps were excluded.

The 48,187 valid rows consolidated to 40,575 distinct timestamps. The 28,871 continuous 25-hour windows were split chronologically 70/15/15: 20,209 training, 4,331 validation, and 4,331 test. The scaler for the LSTM was fit only on training-era observations. The one-layer 32-unit CPU LSTM used Adam, learning rate 0.001, batch size 256, early-stop patience 6, and selected epoch 33.

| Model | Test MAE | Test RMSE |
|---|---:|---:|
| Persistence baseline | 584.520 | 812.334 |
| LSTM | 182.005 | 260.594 |
| Random forest | 140.319 | 215.579 |

The random forest is the most accurate saved forecaster. TreeSHAP was applied only to the forest on a 256-row test sample. The strongest five mean absolute SHAP lags were 1-hour 1331.159, 20-hour 227.631, 24-hour 221.279, 5-hour 100.624, and 23-hour 63.498.

See [deep-learning implementation](deep_learning.py), [metrics](results/deep_learning_metrics.csv), [insights](results/deep_learning_insights.md), [LSTM](models/traffic_lstm.pt), [scaler](models/deep_learning_scaler.joblib), [random forest](models/traffic_random_forest.joblib), [forecast chart](charts/deep_learning_actual_vs_predicted.png), and [TreeSHAP chart](charts/deep_learning_tree_shap_summary.png).

### Task 4: MLflow experiment tracking

Task 4 created one local MLflow run for the persistence baseline, LSTM, and random forest without retraining Task 3. The experiment is `I-94 Next-Hour Traffic Forecasting`, linked to source commit `fa548e38f7f7d0f63c792c61930fb1f856eaa1d1`.

| Model | MLflow run ID | MAE | RMSE |
|---|---|---:|---:|
| Persistence baseline | c9af4bb3355c46b4ad2d9650a94b8c37 | 584.520 | 812.334 |
| LSTM | 9fb85b989069497f8f1ee5d4fe9b389d | 182.005 | 260.594 |
| Random forest | 3500533a660041d28e812125105f20cf | 140.319 | 215.579 |

The run scripts link model files by repository path rather than duplicating the approximately 52 MB random forest artifact.

See [tracking implementation](experiment_tracking.py), [tracking dependencies](requirements_tracking.txt), [SQLite store](mlflow.db), [comparison CSV](results/mlflow_model_comparison.csv), and [Task 4 report](results/task4_experiment_tracking.md).

### Task 5: Historical travel recommendations

Task 5 ranks 1-hour windows by deduplicated timestamp means for weekday/weekend and optional weather filters. The sparse-weather rule falls back after fewer than 20 matching distinct hours.

Examples:

- Rainy weekday, 07:00-11:00: 10:00-11:00, 4,395.4 vehicles/hour, n=164; 28.3% below 07:00-08:00.
- Weekend, 07:00-11:00: 07:00-08:00, 1,600.2 vehicles/hour, n=484; 57.0% below 10:00-11:00.
- Squall weekday fallback: no matching hours in the range, so all weekday weather observations were used; 10:00-11:00, 4,400.5 vehicles/hour, n=1,216.

These are historical patterns, not live westbound-I-94 forecasts because the source has no direction or corridor field.

See [recommendation CLI](recommend_travel.py) and [travel report](results/travel_recommendation_insights.md).

### Task 6: Forecast API and drift monitoring

Task 6 serves the saved Task 3 random forest through POST /predict. It validates exactly 24 finite, non-negative hourly counts and assumes oldest-to-newest lag_24h through lag_1h order.

A live 24-count example returned 4,717.795 vehicles/hour. Direct saved-model inference returned the identical number. A 23-count request was rejected with HTTP 422. The API model version contains source commit `fa548e3` and MLflow run `3500533a660041d28e812125105f20cf`.

The population-stability monitor uses 31,436 training-reference hourly values through 2017-09-13 21:00 UTC and a 0.20 PSI alert threshold. The normal batch measured PSI 0.0298 (PASS); a batch shifted upward by 2,000 vehicles/hour measured 3.8637 (ALERT).

See [API implementation](traffic_api.py), [Task 6 dependencies](requirements_task6.txt), [report](results/task6_traffic_api.md), and [artifact](models/traffic_random_forest.joblib).

### Task 7: Bias and fairness

The 4,331 original forest test forecasts separate into 3,085 weekday forecasts (MAE 139.505) and 1,246 weekend forecasts (MAE 142.333). Weekend MAE is 2.828 vehicles per forecast higher. The counts sum to 4,331 and the count-weighted MAE reconciles to 140.319.

Coverage includes 2,588 hourly gaps; Smoke and Squall are sparse at 20 and 4 distinct dataset hours, respectively. Governance and sustainability recommendations are recorded in the bias/fairness report.

See [bias and fairness report](results/bias_and_fairness.md).

## City mobility recommendations

1. Use the random forest for next-hour operational comparison, retaining persistence and LSTM baselines for fallback and benchmark review.
2. Use the travel recommender as historical decision support only. It does not establish a direction-specific I-94 recommendation.
3. Keep MLflow, model artifacts, source commit, and test metrics linked and reviewable.
4. Treat PSI ALERT and prediction-error degradation as separate signals. An alert should trigger review, not automatic model rollback.
5. Review sparse and missing coverage before applying weather or rare-condition conclusions.
6. Use the fairness report as an operational subgroup review, not proof of protected-class harm.

## Reproduction commands

```bash
python -m pip install -r capstone_part2/requirements.txt
python capstone_part2/pipeline.py

python -m pip install -r capstone_part3/requirements_deep_learning.txt
python capstone_part3/deep_learning.py

python -m pip install -r capstone_part3/requirements_tracking.txt
python capstone_part3/experiment_tracking.py
mlflow ui --backend-store-uri sqlite:///capstone_part3/mlflow.db --host 0.0.0.0 --port 5000

python capstone_part3/recommend_travel.py --day-type weekday --weather Rain --departure-range 07:00-11:00

python -m pip install -r capstone_part3/requirements_task6.txt
uvicorn capstone_part3.traffic_api:app --host 0.0.0.0 --port 8000
python capstone_part3/traffic_api.py --monitor-examples
``