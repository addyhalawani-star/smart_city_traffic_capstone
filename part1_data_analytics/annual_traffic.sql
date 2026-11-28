-- Annual Traffic SQL Queries
-- Date column: date_time
-- Traffic column: traffic_volume

-- 1. Verify the total number of records.
SELECT COUNT(*) AS total_records FROM traffic;

-- 2. Total annual traffic volume for 2012-2017.
SELECT CAST(strftime('%Y', "date_time") AS INTEGER) AS year,
       SUM("traffic_volume") AS annual_traffic_volume,
       COUNT(*) AS record_count
FROM traffic
WHERE CAST(strftime('%Y', "date_time") AS INTEGER) BETWEEN 2012 AND 2017
GROUP BY strftime('%Y', "date_time")
ORDER BY year;

-- 3. Year-on-year absolute and percentage changes.
WITH annual AS (
    SELECT CAST(strftime('%Y', "date_time") AS INTEGER) AS year,
           SUM("traffic_volume") AS traffic_volume
    FROM traffic
    WHERE CAST(strftime('%Y', "date_time") AS INTEGER) BETWEEN 2012 AND 2017
    GROUP BY strftime('%Y', "date_time")
)
SELECT year,
       traffic_volume,
       traffic_volume - LAG(traffic_volume) OVER (ORDER BY year) AS absolute_change,
       ROUND(
           100.0 * (traffic_volume - LAG(traffic_volume) OVER (ORDER BY year))
           / LAG(traffic_volume) OVER (ORDER BY year),
           2
       ) AS percentage_change
FROM annual
ORDER BY year;

-- 4. Record count, unique hourly timestamps and average volume for each year.
SELECT CAST(strftime('%Y', "date_time") AS INTEGER) AS year,
       COUNT(*) AS record_count,
       COUNT(DISTINCT "date_time") AS unique_hourly_timestamps,
       ROUND(AVG("traffic_volume"), 2) AS average_traffic_volume
FROM traffic
WHERE CAST(strftime('%Y', "date_time") AS INTEGER) BETWEEN 2012 AND 2017
GROUP BY strftime('%Y', "date_time")
ORDER BY year;

-- 5. Incomplete years.
-- Incomplete means fewer unique timestamps than the 8760/8784 hours in a year.
WITH hourly AS (
    SELECT CAST(strftime('%Y', "date_time") AS INTEGER) AS year,
           COUNT(DISTINCT "date_time") AS unique_timestamps,
           COUNT(*) AS record_count,
           COUNT(*) - COUNT(DISTINCT "date_time") AS repeated_timestamp_extra_records
    FROM traffic
    WHERE CAST(strftime('%Y', "date_time") AS INTEGER) BETWEEN 2012 AND 2017
    GROUP BY strftime('%Y', "date_time")
)
SELECT year,
       record_count,
       unique_timestamps,
       CASE WHEN (year % 4 = 0 AND (year % 100 != 0 OR year % 400 = 0))
            THEN 8784 ELSE 8760 END AS expected_hourly_timestamps,
       CASE WHEN unique_timestamps <
            (CASE WHEN (year % 4 = 0 AND (year % 100 != 0 OR year % 400 = 0))
                  THEN 8784 ELSE 8760 END)
            THEN 'Incomplete' ELSE 'Complete' END AS year_status,
       repeated_timestamp_extra_records
FROM hourly
ORDER BY year;

-- 6. Repeated timestamps.
SELECT "date_time" AS timestamp,
       COUNT(*) AS repeated_record_count
FROM traffic
WHERE CAST(strftime('%Y', "date_time") AS INTEGER) BETWEEN 2012 AND 2017
GROUP BY "date_time"
HAVING COUNT(*) > 1
ORDER BY repeated_record_count DESC, timestamp;
