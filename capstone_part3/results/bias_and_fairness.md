# Task 7: Bias and Fairness Review

## Scope and coverage

The usable source is `capstone_part2/processed_traffic.csv`: 48,187 valid rows, from 2012-10-02 09:00 UTC through 2018-09-30 23:00 UTC, consolidated into 40,575 distinct timestamp hours. It covers historical traffic observations across the modeled period, but the repository does not contain a direction or corridor field. Therefore, the report's repeated references to I-94 and westbound travel are project-facing scope labels, not verified coverage claims. The available estimates are not demonstrated to describe westbound I-94 traffic separately from other traffic represented by the source.

The hourly series contains 2,588 timestamp gaps longer than one hour. Missing gaps limit the number of continuous 24-hour forecast windows and may make periods after or around outages less representative. The Task 3 workflow generated 28,871 continuous windows and skipped 11,680 candidate windows crossing missing-hour gaps.

Weather coverage is uneven. In the dataset, Smoke has 20 records and Squall has 4 records, while Clear has 13,384. Rare conditions have little or no support in some day-type and time-range slices. Task 5 therefore disclosed all-weather fallback rather than presenting a sparse estimate as precise. These limitations mean that model performance and travel recommendations should not be generalized to missing periods, rare weather states, locations, or directions without additional evidence.

## Accident-risk proxy label

Task 1 defines `high_risk` in [supervised_learning.py](../supervised_learning.py) as a derived label:

```text
high_risk = 1 only when congestion is High or Severe
             AND the weather text contains a severe-weather or low-visibility term
otherwise 0
```

The severe-weather terms are thunderstorm, tornado, hurricane, blizzard, heavy snow, heavy rain, freezing rain, and ice storm. The low-visibility terms are fog, mist, haze, smoke, dust, sand, and "low visibility". Congestion itself is assigned from traffic-volume quartiles from the training-only split: Low <= q25, Medium <= q50, High <= q75, and Severe > q75.

This proxy is explicitly not observed accident or crash data. A high supervised-classification score measures agreement with that deterministic weather-and-congestion rule, not the ability to predict real-world crash occurrence or severity. It can also reproduce choices embedded in the rule, so it cannot establish causation or prove that forecasted congestion or adverse weather caused accidents.

## Uneven forecast error by day type

The saved Task 3 random forest was used on the original chronological test split. The test forecasts contain 4,331 observations and were divided by the timestamp's weekday/weekend status.

| Group | Test forecasts | MAE (vehicles/forecast) |
|---|---:|---:|
| Weekday | 3,085 | 139.505 |
| Weekend | 1,246 | 142.333 |
| Overall | 4,331 | 140.319 |

The counts sum exactly to 4,331. The count-weighted group MAE is:

```text
(3,085 * 139.505 + 1,246 * 142.333) / 4,331 = 140.318...,
which rounds to 140.319 vehicles/forecast.
```

The weekend subgroup has the larger MAE, by 2.828 vehicles per forecast (142.333 - 139.505). This is a small 2.0% relative difference compared with weekday MAE, but it is measured on only a broad calendar grouping. It does not identify protected groups or prove discrimination, and the split can reflect differences in traffic mix, sample size, or temporal coverage. Weekdays also have 71.2% of the test observations, so the combined result is more influenced by weekday behavior.

The evidence supports an operational question, not a fairness conclusion: the random forest's error is slightly higher on weekends. A broader review would require uncertainty intervals, multiple time periods, weather and location segments, and a business-defined harm threshold before deciding that the difference is material.

The comparison can be reproduced from the repository root with:

```bash
python -c 'import numpy as np, pandas as pd, joblib; from capstone_part3.deep_learning import build_contiguous_windows, load_hourly_traffic, DATA_PATH; hourly,_=load_hourly_traffic(DATA_PATH); x,y,t,_=build_contiguous_windows(hourly); n=len(y); train=int(n*0.70); validation=int(n*0.85); test=np.arange(validation,n); model=joblib.load("capstone_part3/models/traffic_random_forest.joblib"); pred=model.predict(x[test]); actual=y[test]; ts=t[test]; mae=lambda mask: float(np.mean(np.abs(actual[mask]-pred[mask]))); weekday=ts.dayofweek<5; print("weekday",weekday.sum(),mae(weekday)); print("weekend",(~weekday).sum(),mae(~weekday)); print("overall",len(actual),float(np.mean(np.abs(actual-pred)))); print("counts_sum",weekday.sum()+(~weekday).sum()); print("weighted",(weekday.sum()*mae(weekday)+(~weekday).sum()*mae(~weekday))/len(actual))'
```

The command uses the saved [deep_learning.py](../deep_learning.py) window builder and split, and the saved [traffic_random_forest.joblib](../models/traffic_random_forest.joblib) model.

## Governance

A PSI alert from the Task 6 service should be reviewed jointly by an operations owner, an ML/data owner, and a traffic-safety or domain reviewer. The reviewer should check:

- whether the PSI batch is representative and whether 256 observations are enough for its requested period;
- whether the traffic-count distribution changed, which bins moved, and whether the change is seasonal or due to a data pipeline/schema issue;
- recent API prediction-error data rather than using PSI alone;
- weather, missing-hour, holiday, and weekday/weekend coverage in the changed period;
- the source commit, MLflow run, model artifact, and whether model inputs still match oldest-to-newest lag_24h through lag_1h ordering;
- calibration and operational consequences for the affected hour or day type.

Task 6's documented alert threshold is PSI >= 0.20. In the repository's example, the normal batch measured 0.0298 and passed, while a batch shifted upward by 2,000 vehicles/hour measured 3.8637 and alerted. A PASS is only an input-distribution signal, not proof of forecast quality.

Until investigation is complete, recommendations or automation should be paused or reverted to the previous approved model when there is a sustained ALERT, a pipeline/data-integrity failure, material deterioration in MAE or RMSE, new sparse or missing coverage, or evidence that inputs are outside the model's historical domain. Rollback or suspension should also occur if a model's outputs are used for safety decisions and the review cannot establish that they remain reliable. The policy should require a named owner, incident timestamp, replacement model/run ID, and post-resolution validation.

## Sustainability

The three Task 3 comparators have measured test MAE/RMSE of:

| Model | MAE | RMSE | Relative resource posture |
|---|---:|---:|---|
| Persistence baseline | 584.520 | 812.334 | Lowest serving cost and complexity; deterministic and auditable |
| Random forest | 140.319 | 215.579 | Moderate training/serving cost; 52 MB saved artifact; provides the strongest measured accuracy in this comparison |
| LSTM | 182.005 | 260.594 | Highest framework/runtime complexity and retraining cost; higher CPU/GPU memory and dependency surface |

The random forest is the most accurate of the tested candidates, but it has a large serialized artifact and may require more memory and dependency maintenance than persistence. The persistence baseline is substantially less accurate but is cheap to serve and can be a fallback or monitoring benchmark. The LSTM reduces error relative to persistence but performed worse than the random forest and adds PyTorch, early-stopping, and checkpoint complexity.

Resource judgments not supplied by a benchmark are qualitative: no wall-clock, energy, memory, or sustained-request load measurements are available. Before production, the responsible team should benchmark CPU latency, memory, startup time, throughput, retraining frequency, and failure recovery for each candidate. The sustainable choice depends on the acceptable MAE and whether the operational benefit is worth added compute and maintenance. The system should preserve the baseline for low-cost fallback and rollback.

## Repository evidence

Relevant files:

- [processed traffic dataset](../../capstone_part2/processed_traffic.csv)
- [Task 1 supervised-learning proxy](../supervised_learning.py)
- [Task 3 forecasting implementation](../deep_learning.py)
- [Task 3 metrics](deep_learning_metrics.csv)
- [Task 3 insights](deep_learning_insights.md)
- [Task 3 random forest artifact](../models/traffic_random_forest.joblib)
- [Task 4 MLflow comparison](mlflow_model_comparison.csv)
- [Task 6 API](../traffic_api.py)
- [Task 6 API report](task6_traffic_api.md)
- [Task 5 travel recommendations](travel_recommendation_insights.md)
