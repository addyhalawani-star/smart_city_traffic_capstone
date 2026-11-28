
WITH valid_holiday_records AS (
    SELECT
        CASE
            WHEN date(date_time) IN ('2015-01-01','2016-01-01','2017-01-01')
            THEN 'New Year''s Day'
            ELSE 'Labor Day'
        END AS holiday,
        CAST(strftime('%Y', date_time) AS INTEGER) AS year,
        date(date_time) AS record_date,
        temp,
        traffic_volume
    FROM traffic
    WHERE
        date(date_time) IN (
            '2015-01-01','2016-01-01','2017-01-01',
            '2015-09-07','2016-09-05','2017-09-04'
        )
        AND temp IS NOT NULL
        AND temp > 0
), yearly AS (
    SELECT
        holiday,
        year,
        ROUND(AVG(temp - 273.15), 2) AS average_temperature_celsius,
        ROUND(MIN(temp - 273.15), 2) AS minimum_temperature_celsius,
        ROUND(MAX(temp - 273.15), 2) AS maximum_temperature_celsius,
        ROUND(AVG(traffic_volume), 2) AS average_traffic_volume,
        COUNT(*) AS record_count,
        COUNT(DISTINCT record_date) AS dates_with_records
    FROM valid_holiday_records
    GROUP BY holiday, year
)
SELECT
    holiday,
    year,
    average_temperature_celsius,
    minimum_temperature_celsius,
    maximum_temperature_celsius,
    average_traffic_volume,
    record_count,
    dates_with_records,
    ROUND(average_temperature_celsius -
          LAG(average_temperature_celsius) OVER (
              PARTITION BY holiday ORDER BY year
          ), 2) AS year_on_year_temperature_change_celsius
FROM yearly
ORDER BY holiday, year;
