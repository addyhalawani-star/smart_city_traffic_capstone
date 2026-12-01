# Task 5: Historical Travel Window Recommendations

## Run instructions

From the repository root with the project environment active, run:

```bash
python capstone_part3/recommend_travel.py --help
python capstone_part3/recommend_travel.py --day-type weekday --weather Rain --departure-range 07:00-11:00
python capstone_part3/recommend_travel.py --day-type weekend --departure-range 07:00-11:00
python capstone_part3/recommend_travel.py --day-type weekday --weather Squall --departure-range 07:00-11:00
```

The end of the range is exclusive: `07:00-11:00` compares `07:00-08:00`, `08:00-09:00`, `09:00-10:00`, and `10:00-11:00`. The CLI logs progress and scope warnings to stderr and the Part 3 `ml_pipeline.log`; recommendations are printed to stdout.

## Methodology

The CLI reads `capstone_part2/processed_traffic.csv`, parsing `date_time`, `traffic_volume`, `weather_main`, and `is_weekend`. Missing day-type flags are derived from the timestamp. It applies the selected day type, optional exact weather condition (case-insensitive), and requested departure range, then consolidates records by timestamp before calculating each window's mean. A timestamp contributes once to a candidate window even if multiple source rows or weather observations describe that hour. `n` is the number of distinct timestamps used for that hourly estimate.

Windows are ranked by ascending historical mean traffic volume; the recommendation compares the least-busy estimate with the busiest eligible estimate in the requested range. For a requested weather condition with fewer than 20 distinct matching hourly observations across the selected day type and range, the CLI falls back to all available weather observations for that day type and range and prints the fallback and the data used. If a weather filter is sufficiently populated but a particular hour has no matching records, that hour is omitted instead of borrowing another weather condition.

The estimate is a historical pattern, not a real-time forecast. Where available, the CLI adds Task 2's training-quartile thresholds: Low <= 1,186; Medium <= 3,377; High <= 4,939; Severe > 4,939 vehicles/hour.

## Example recommendations

### Rainy weekday

Command:

```bash
python capstone_part3/recommend_travel.py --day-type weekday --weather Rain --departure-range 07:00-11:00
```

Captured recommendation output:

```text
Historical I-94 travel window comparison
Estimates describe historical patterns, not live traffic or a forecast.
The source dataset does not identify roadway direction or corridor, so results are not verified westbound-only.
Conditions: weekday; weather=Rain; departure range 07:00-11:00.

Ranked one-hour windows (lower historical mean first):
1. 10:00-11:00: 4,395.4 vehicles/hour (n=164 distinct hourly observations)
2. 09:00-10:00: 4,966.8 vehicles/hour (n=168 distinct hourly observations)
3. 08:00-09:00: 5,613.7 vehicles/hour (n=167 distinct hourly observations)
4. 07:00-08:00: 6,132.0 vehicles/hour (n=167 distinct hourly observations)

Recommendation: for a weekday trip, the lowest historical mean is 10:00-11:00, at 4,395.4 vehicles/hour from 164 distinct hourly observations. That is 1,736.7 fewer vehicles/hour (28.3% lower) than the busiest eligible window, 07:00-08:00 at 6,132.0 vehicles/hour (n=167).
Task 2 context: this mean falls in the High quartile category (Low <= 1,186; Medium <= 3,377; High <= 4,939; Severe > 4,939).
Scope limitation: traffic is aggregated dataset history; no direction or road identifier is available.
```

Recommendation: `10:00-11:00`, 4,395.4 vehicles/hour, from 164 distinct hourly observations. The estimate is 28.3% below the busiest eligible hour and falls in Task 2's High category.

### Weekend

Command:

```bash
python capstone_part3/recommend_travel.py --day-type weekend --departure-range 07:00-11:00
```

Captured recommendation output:

```text
Historical I-94 travel window comparison
Estimates describe historical patterns, not live traffic or a forecast.
The source dataset does not identify roadway direction or corridor, so results are not verified westbound-only.
Conditions: weekend; weather=all available; departure range 07:00-11:00.

Ranked one-hour windows (lower historical mean first):
1. 07:00-08:00: 1,600.2 vehicles/hour (n=484 distinct hourly observations)
2. 08:00-09:00: 2,353.9 vehicles/hour (n=490 distinct hourly observations)
3. 09:00-10:00: 3,132.9 vehicles/hour (n=469 distinct hourly observations)
4. 10:00-11:00: 3,718.4 vehicles/hour (n=489 distinct hourly observations)

Recommendation: for a weekend trip, the lowest historical mean is 07:00-08:00, at 1,600.2 vehicles/hour from 484 distinct hourly observations. That is 2,118.2 fewer vehicles/hour (57.0% lower) than the busiest eligible window, 10:00-11:00 at 3,718.4 vehicles/hour (n=489).
Task 2 context: this mean falls in the Medium quartile category (Low <= 1,186; Medium <= 3,377; High <= 4,939; Severe > 4,939).
Scope limitation: traffic is aggregated dataset history; no direction or road identifier is available.
```

Recommendation: `07:00-08:00`, 1,600.2 vehicles/hour, from 484 distinct hourly observations. The estimate is 57.0% below the busiest eligible hour and falls in Task 2's Medium category.

### Sparse weather fallback

Command:

```bash
python capstone_part3/recommend_travel.py --day-type weekday --weather Squall --departure-range 07:00-11:00
```

Captured recommendation output:

```text
Historical I-94 travel window comparison
Estimates describe historical patterns, not live traffic or a forecast.
The source dataset does not identify roadway direction or corridor, so results are not verified westbound-only.
Conditions: weekday; weather=all available; departure range 07:00-11:00.
Weather fallback: Weather condition 'Squall' has only 0 distinct hourly observations for this day type and departure range (minimum 20); falling back to all available weather observations.

Ranked one-hour windows (lower historical mean first):
1. 10:00-11:00: 4,400.5 vehicles/hour (n=1216 distinct hourly observations)
2. 09:00-10:00: 4,900.6 vehicles/hour (n=1170 distinct hourly observations)
3. 08:00-09:00: 5,508.9 vehicles/hour (n=1199 distinct hourly observations)
4. 07:00-08:00: 6,061.2 vehicles/hour (n=1188 distinct hourly observations)

Recommendation: for a weekday trip, the lowest historical mean is 10:00-11:00, at 4,400.5 vehicles/hour from 1216 distinct hourly observations. That is 1,660.7 fewer vehicles/hour (27.4% lower) than the busiest eligible window, 07:00-08:00 at 6,061.2 vehicles/hour (n=1188).
Task 2 context: this mean falls in the High quartile category (Low <= 1,186; Medium <= 3,377; High <= 4,939; Severe > 4,939).
Scope limitation: traffic is aggregated dataset history; no direction or road identifier is available.
```

In this case there were no Squall observations at all in the selected weekday/range, so the estimate explicitly uses all weather conditions for weekday departures from 07:00 through 11:00. The recommended hour is `10:00-11:00`, at 4,400.5 vehicles/hour from 1,216 distinct hourly observations; this falls in Task 2's High category.

## Limitations

The processed Metro Interstate traffic dataset has no road-name or travel-direction column. Although this capstone frames the tool for the westbound I-94 corridor, these estimates cannot be verified as westbound or corridor-specific. Traffic volumes are historical hourly observations and should not be read as live conditions or causal effects. Weather filtering can produce sparse samples; whenever the 20-hour minimum is not met, the CLI clearly identifies its all-weather fallback. Observation counts describe distinct timestamps, not independent days, vehicles, or sensor readings.