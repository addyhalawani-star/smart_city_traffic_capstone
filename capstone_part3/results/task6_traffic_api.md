# Task 6: Traffic Forecast API and Drift Monitoring

## Served model

The API serves the saved Task 3 random forest at `capstone_part3/models/traffic_random_forest.joblib`. Its model version is `task3-random-forest-fa548e3-3500533a660041d28e812125f20cf`; source commit `fa548e38f7f7d0f63c792c61930fb1f856eaa1d1`; MLflow run `3500533a660041d28e812125f20cf`. The model takes 24 raw hourly traffic values in oldest-to-newest order, corresponding directly to `lag_24h` through `lag_1h`; no scaler or other preprocessing is used by this forest.

The recorded RandomForestRegressor parameters are `n_estimators=160`, `max_depth=14`, `min_samples_leaf=2`, `max_features=0.8`, `n_jobs=1`, and `random_state=42`. On the saved Task 3 chronological test split of 4,331 windows it achieved MAE 140.319 and RMSE 215.579 vehicles/hour. These are the imported Task 3 metrics recorded in the existing MLflow run, not a fresh evaluation.

## Run locally

From the repository root, activate the project environment and start the API:

```bash
source .venv/bin/activate
python -m pip install -r capstone_part3/requirements_task6.txt
uvicorn capstone_part3.traffic_api:app --host 0.0.0.0 --port 8000
```

In another terminal, POST the example 24 hourly counts (2012-10-03 18:00 through 2012-10-04 17:00 UTC, oldest first):

```bash
curl -sS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"traffic_counts":[4623,3591,2898,2637,1777,1015,598,369,312,367,835,2726,5689,6990,5985,5309,4603,4884,5104,5178,5501,5713,6292,6057]}'
```

The actual API response was:

```json
{"prediction_vehicles_per_hour":4717.795232764888,"unit":"vehicles/hour","model_version":"task3-random-forest-fa548e3-3500533a660041d28e812125f20cf","source_commit":"fa548e38f7f7d0f63c792c61930fb1f856eaa1d1","mlflow_run_id":"3500533a660041d28e812125f20cf","model_artifact":"capstone_part3/models/traffic_random_forest.joblib","feature_order":"oldest_to_newest (lag_24h through lag_1h)"}
```

Direct inference with the same list and the saved artifact used:

```bash
python -c 'import joblib,numpy as np; counts=[4623,3591,2898,2637,1777,1015,598,369,312,367,835,2726,5689,6990,5985,5309,4603,4884,5104,5178,5501,5713,6292,6057]; model=joblib.load("capstone_part3/models/traffic_random_forest.joblib"); print(float(model.predict(np.asarray(counts,dtype=float).reshape(1,24))[0]))'
```

It returned `4717.795232764888`, identical to the API forecast.

## Input validation

The endpoint requires exactly 24 finite, non-negative numeric traffic counts. Sending 23 values returned HTTP 422:

```bash
curl -sS -w '\nHTTP_STATUS=%{http_code}\n' -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"traffic_counts":[4623,3591,2898,2637,1777,1015,598,369,312,367,835,2726,5689,6990,5985,5309,4603,4884,5104,5178,5501,5713,6292]}'
```

```text
{"detail":[{"type":"too_short","loc":["body","traffic_counts"],"msg":"List should have at least 24 items after validation, not 23","input":[4623,3591,2898,2637,1777,1015,598,369,312,367,835,2726,5689,6990,5985,5309,4603,4884,5104,5178,5501,5713,6292],"ctx":{"field_type":"List","min_length":24,"actual_length":23}}]}
HTTP_STATUS=422
```

## Feature drift simulation

Run the deterministic monitoring examples with:

```bash
python capstone_part3/traffic_api.py --monitor-examples
```

The monitor reconstructs Task 3's duplicate-averaged hourly series and uses the first 70% of continuous windows for its training reference: 31,436 hourly values through `2017-09-13T21:00:00+00:00`. It bins the univariate traffic-volume distributions by training-reference quintiles (20th, 40th, 60th, and 80th percentiles), applies Population Stability Index with 1e-6 smoothing, and alerts at PSI >= 0.20. PSI below 0.20 is PASS. The normal batch is a deterministic sample of 256 reference values; the shifted batch adds 2,000 vehicles/hour to each value.

Actual monitor output:

```text
Traffic input drift monitor (binned Population Stability Index)
Training reference: 31436 hourly values through 2017-09-13T21:00:00+00:00 (Task 3 training portion of 28871 continuous windows).
Decision rule: PSI >= 0.20 is ALERT; PSI < 0.20 is PASS.
normal: PASS (PSI=0.0298, threshold=0.20, n=256; sampled with replacement from training-period traffic)
shifted: ALERT (PSI=3.8637, threshold=0.20, n=256; normal batch shifted upward by 2,000 vehicles/hour)
```

## Limitations

The monitor demonstrates univariate input-distribution shift; it does not measure changes in forecast error or establish that a shifted batch harms predictions. The simulated shift is deliberately large and synthetic. The saved model and its test scores reflect one historical chronological evaluation and may not generalize to other periods or locations. The source data does not establish a specific road direction, so the API is not a verified westbound-only or live traffic service.