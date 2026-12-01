# Part 2: Methodology and Findings

## Methodology

The Part 2 pipeline starts from the Metro Interstate traffic source and standardizes the data for analysis. It filters invalid or unusable records, removes exact duplicate observations, handles missing values, creates traffic-volume categories, and writes the cleaned and processed datasets. The pipeline log records 48,187 rows in the cleaned and processed outputs.

The source timestamp is parsed into the time components needed for analysis, including hour, day of week, month, year, and named day. Engineering also creates sine/cosine encodings for the hour and a weekend flag. Rush-hour, holiday, normalized temperature, and normalized cloud-cover features are added where supported by the source. Weather condition dummy variables and congestion labels are then created for the downstream dashboards and models.

The processed dataset keeps 48,187 rows and 34 columns. The pipeline sample log reports congestion thresholds of Low <= 2,157, Medium <= 4,585.62, and High > 4,585.62 for its implemented 33rd/67th percentile split. Later Task 1/Task 2 work uses its own saved training-only quartile thresholds, so the two threshold definitions should not be conflated.

## Annual and hourly traffic patterns

The average traffic volume by hour rises toward the daytime and early-evening peak and is lowest overnight. The Part 2 weekday/weekend chart shows lower volumes on weekends overall, with a different time pattern than weekdays.

## Weather and environment relationships

The weather chart shows how mean traffic volume varies across weather categories. Clear, cloudy, rain, fog, snow, and other conditions should be compared cautiously because category sample sizes differ and the data is observational.

The temperature-versus-traffic chart uses processed rows with usable `temp_celsius` and `traffic_volume` values. The measured Pearson correlation is 0.1303 before filtering zero Kelvin, 0.1323 after filtering zero Kelvin. This is a weak positive relationship: higher temperatures in the usable observations are associated with slightly higher traffic volume, but temperature explains little of the observed variation.

The correlation heatmap is computed from numeric features including traffic volume, temperature, rainfall, snowfall, cloud coverage, hour, and calendar fields. `traffic_volume` has a weak positive relationship with `temp_celsius` (0.13), a near-zero relationship with snowfall, and essentially no relationship with rainfall in the processed sample. The strongest relationships in the heatmap are expected calendar/time encodings and seasonal components, not causal weather effects.

## Dashboard chart findings

1. **Average traffic by hour:** traffic is lowest overnight and increases substantially during commuting periods.
2. **Average traffic by day:** volume varies by weekday, with a generally lower weekend pattern.
3. **Traffic by weather:** weather categories show different average volumes, but category counts and missing records may affect stability.
4. **Weekday versus weekend:** weekdays carry higher aggregate and typical commute-period traffic than weekends.
5. **Temperature versus traffic:** the trend is weakly positive, with Pearson r=0.1303 before excluding zero Kelvin and r=0.1323 after filtering.
6. **Correlation heatmap:** traffic volume is weakly associated with temperature and hour/calendar features, with no strong single linear predictor among the plotted environmental fields.

## Implications

Planners should use the hourly and weekday/weekend patterns for historical scheduling context, not as evidence of causation or real-time demand. Temperature, rain, snow, cloud cover, and weather categories describe observed associations. Missing timestamps, repeated timestamps, sparse weather categories, and incomplete years should be disclosed alongside aggregates. These results support exploratory mobility planning, while the later forecasting and API tasks provide separate next-hour estimates.

## Reproduction

The pipeline and chart workflow can be run from the repository root with:

```bash
python -m pip install -r capstone_part2/requirements.txt
python capstone_part2/pipeline.py
```

Supporting artifacts: [cleaned traffic](cleaned_traffic.csv), [processed traffic](processed_traffic.csv), [pipeline log](pipeline.log), [Part 2 charts](charts), and [Part 2 README](README.md).
