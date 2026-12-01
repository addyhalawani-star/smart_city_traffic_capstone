# Part 1: Traffic Analytics Insights

## Annual traffic and variability

The source contains 48,204 records and 48,187 processed observations after Part 2 cleaning. Annual result records show traffic volume rising from 8,208,767 vehicles in 2012 to 35,428,156 in 2017, with a 243.26% year-on-year increase in 2013 and a 44.17% decrease in 2014. The 2017 average was 3,340.70 vehicles per unique hourly record, close to the full descriptive mean of 3,259.82 and median of 3,380.

These totals should not be read as complete comparable annual demand. The saved incomplete-year table marks 2012-2017 as incomplete: each year has fewer than an expected 8,760 hourly timestamps, and repeated timestamp records add extra observations. 2017 had 8,713 unique hourly timestamps against 8,760 expected, while 2013 had 7,294 of 8,760. Planners should compare average hourly volume or normalize by observed hours rather than comparing raw annual totals alone. The traffic standard deviation is 1,986.86, with a minimum of 0 and maximum of 7,280, confirming high hour-to-hour variability.

## Holiday temperatures

For New Year's Day, available records show average temperatures of -6.12 C in 2016 and -3.06 C in 2017, with mean traffic rising from 1,815.21 to 2,127.63 vehicles/hour. The 2015 date had no recorded holiday data. Labor Day average temperatures fell from 22.17 C in 2015 to 21.60 C in 2016 and 17.48 C in 2017. Mean traffic was 2,430.29, 1,868.35, and 2,525.68 vehicles/hour in those years. These are small, incomplete holiday samples, so they support descriptive planning comparisons rather than a temperature-driven holiday forecast.

## Temperature and traffic relationship

The valid-temperature correlation with traffic volume is about 0.13 in both the before- and after-zero-Kelvin-filter checks (0.1303 and 0.1323). This is weak positive association, not evidence that temperature causes congestion. Commuters may see weather interact with traffic, but temperature alone does not explain most volume variation. The correlation heatmap should therefore be used alongside hour, weekday/weekend, weather, and precipitation features.

## Congestion probabilities

The probability analysis defines congestion as traffic volume above 5,500 vehicles/hour. Congestion occurred in 7,100 of 48,204 rows, P(congestion) = 0.1473. Clear weather occurred in 13,391 rows, P(clear) = 0.2778. P(congestion and clear) = 0.0366. Among congested rows, P(clear | congestion) = 0.2483. Among congested rows with valid nonzero temperature, 1,867 of 2,862 eligible rows had temperatures above 292 K, giving P(high temperature | congestion) = 0.2630.

The joint probability differs from the product of individual probabilities by -0.0043, showing evidence that congestion and clear weather are not independent in this table. The odds ratio for Clear versus Clouds is 0.7354: the estimated congestion odds are lower in Clear weather than in Clouds. This is descriptive association, not a causal or route-specific conclusion.

## Implications for mobility planning

Planners should schedule capacity and messaging around hourly peaks, not only annual totals. The strong variability and incomplete hourly coverage mean that data gaps and repeated timestamps require explicit handling before comparisons or forecasts. Holiday effects should be interpreted cautiously because some dates have no records. Weather and temperature are useful contextual features, but the weak temperature correlation and weather odds ratios show that they do not, by themselves, explain congestion. [Saved charts](../../capstone_part2/charts) and the dashboard should accompany these findings when presenting operational choices.

## Evidence

- [Annual traffic results](annual_traffic_results.csv)
- [Descriptive statistics](descriptive_statistics_results.csv)
- [Holiday-temperature results](holiday_temperature_results.csv)
- [Probability results](probability_results.csv)
- [Annual traffic SQL](annual_traffic.sql)
- [Holiday-temperature SQL](holiday_temperature.sql)
- [Probability Python analysis](probability_analysis.py)
- [Power BI dashboard](smart_City_traffic_Dashboard.pbix)
