# Smart City Traffic Intelligence

NUS Smart City Traffic Intelligence capstone repository.

## Submission overview

- [Final capstone report](capstone_part3/final_capstone_report.md)
- [Bias and fairness report](capstone_part3/results/bias_and_fairness.md)
- [Power BI dashboard](part1_data_analytics/smart_City_traffic_Dashboard.pbix)
- [Traffic SQLite database](data/traffic.db)
- [Processed traffic data](capstone_part2/processed_traffic.csv)

## Part 1: SQL and data analytics

The first submission part contains Python and SQL analysis for traffic volume, holidays, temperatures, probabilities, and annual trends.

- [Python/SQL analytics directory](part1_data_analytics)
- [Annual traffic SQL](part1_data_analytics/annual_traffic.sql)
- [Holiday-temperature SQL](part1_data_analytics/holiday_temperature.sql)
- [Probability analysis](part1_data_analytics/probability_analysis.py)
- [Annual traffic results](part1_data_analytics/annual_traffic_results.csv)
- [Descriptive statistics results](part1_data_analytics/descriptive_statistics_results.csv)
- [Holiday-temperature results](part1_data_analytics/holiday_temperature_results.csv)
- [Probability results](part1_data_analytics/probability_results.csv)
- [Power BI dashboard](part1_data_analytics/smart_City_traffic_Dashboard.pbix)

Run the saved Python analyses from the repository root:

```bash
python part1_data_analytics/descriptive_statistics.py
python part1_data_analytics/annual_traffic.py
python part1_data_analytics/holiday_temperature.py
python part1_data_analytics/probability_analysis.py
```

## Part 2: Pipeline and visualizations

The Part 2 pipeline cleans the source data, engineers features, creates congestion labels, and generates the analysis charts.

- [Part 2 README and methodology](capstone_part2/README.md)
- [Pipeline entry point](capstone_part2/pipeline.py)
- [Data cleaning](capstone_part2/data_pipeline.py)
- [Feature engineering](capstone_part2/feature_engineering.py)
- [Visualization script](capstone_part2/visualizations.py)
- [Processed dataset](capstone_part2/processed_traffic.csv)
- [Visualizations](capstone_part2/charts)
- [Sample pipeline log](capstone_part2/pipeline.log)

```bash
python -m pip install -r capstone_part2/requirements.txt
python capstone_part2/pipeline.py
python capstone_part2/traffic_app.py
```

## Part 3: Modeling and operational tools

### Task 1: Supervised learning

- [Supervised-learning implementation](capstone_part3/supervised_learning.py)
- [Model metrics](capstone_part3/results/model_metrics.csv)
- [Saved models](capstone_part3/models)
- [Task 1 charts](capstone_part3/charts)
- [Threshold and proxy definitions](capstone_part3/results/feature_definitions_and_thresholds.json)

```bash
python capstone_part3/supervised_learning.py
```

### Task 2: Clustering and association rules

- [Unsupervised-learning implementation](capstone_part3/unsupervised_learning.py)
- [Association rules](capstone_part3/results/association_rules.csv)
- [Clustering metrics](capstone_part3/results/cluster_evaluation.csv)
- [Unsupervised insights](capstone_part3/results/unsupervised_insights.md)
- [Clustering charts](capstone_part3/charts)

```bash
python capstone_part3/unsupervised_learning.py
```

### Task 3: Deep-learning forecast

- [Deep-learning implementation](capstone_part3/deep_learning.py)
- [Task 3 dependencies](capstone_part3/requirements_deep_learning.txt)
- [Forecast metrics](capstone_part3/results/deep_learning_metrics.csv)
- [Forecast insights](capstone_part3/results/deep_learning_insights.md)
- [LSTM](capstone_part3/models/traffic_lstm.pt)
- [LSTM scaler](capstone_part3/models/deep_learning_scaler.joblib)
- [Saved random forest](capstone_part3/models/traffic_random_forest.joblib)
- [Actual-versus-predicted chart](capstone_part3/charts/deep_learning_actual_vs_predicted.png)
- [TreeSHAP chart](capstone_part3/charts/deep_learning_tree_shap_summary.png)

```bash
python -m pip install -r capstone_part3/requirements_deep_learning.txt
python capstone_part3/deep_learning.py
```

### Task 4: MLflow experiment tracking

- [Experiment-tracking implementation](capstone_part3/experiment_tracking.py)
- [Tracking dependencies](capstone_part3/requirements_tracking.txt)
- [Local MLflow database](capstone_part3/mlflow.db)
- [MLflow comparison CSV](capstone_part3/results/mlflow_model_comparison.csv)
- [Task 4 report](capstone_part3/results/task4_experiment_tracking.md)

```bash
python -m pip install -r capstone_part3/requirements_tracking.txt
python capstone_part3/experiment_tracking.py
mlflow ui --backend-store-uri sqlite:///capstone_part3/mlflow.db --host 0.0.0.0 --port 5000
```

### Task 5: Historical travel recommender

- [Travel recommender](capstone_part3/recommend_travel.py)
- [Travel recommendation report](capstone_part3/results/travel_recommendation_insights.md)

```bash
python capstone_part3/recommend_travel.py --help
python capstone_part3/recommend_travel.py --day-type weekday --weather Rain --departure-range 07:00-11:00
python capstone_part3/recommend_travel.py --day-type weekend --departure-range 07:00-11:00
python capstone_part3/recommend_travel.py --day-type weekday --weather Squall --departure-range 07:00-11:00
```

### Task 6: API and drift monitoring

- [FastAPI application](capstone_part3/traffic_api.py)
- [API dependencies](capstone_part3/requirements_task6.txt)
- [Task 6 report](capstone_part3/results/task6_traffic_api.md)

```bash
python -m pip install -r capstone_part3/requirements_task6.txt
uvicorn capstone_part3.traffic_api:app --host 0.0.0.0 --port 8000
python capstone_part3/traffic_api.py --monitor-examples
```

A valid prediction request contains exactly 24 finite, non-negative hourly counts:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"traffic_counts":[4623,3591,2898,2637,1777,1015,598,369,312,367,835,2726,5689,6990,5985,5309,4603,4884,5104,5178,5501,5713,6292,6057]}'
```

### Task 7: Bias and fairness

- [Bias and fairness report](capstone_part3/results/bias_and_fairness.md)

## Final review

- [Final capstone report](capstone_part3/final_capstone_report.md)
- [ML pipeline log](capstone_part3/ml_pipeline.log)
- [Part 2 pipeline log](capstone_part2/pipeline.log)

## Scope limitation

The repository does not identify westbound I-94 direction or live road conditions. Saved estimates describe historical traffic patterns, not verified corridor-specific or real-time operations. The Task 1 accident-risk output is a rule-based proxy and cannot establish actual crash risk.
