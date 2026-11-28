"""Compare holiday temperatures and traffic in data/traffic.db for 2015-2017."""

import csv
import sqlite3
from pathlib import Path


BASE = Path(__file__).resolve().parent
DB = BASE.parent / "data" / "traffic.db"
SQL_FILE = BASE / "holiday_temperature.sql"
CSV_FILE = BASE / "holiday_temperature_results.csv"

# Calendar dates: New Year's Day is January 1; Labor Day is the first Monday in September.
HOLIDAY_DATES = {
    ("New Year's Day", 2015): "2015-01-01",
    ("New Year's Day", 2016): "2016-01-01",
    ("New Year's Day", 2017): "2017-01-01",
    ("Labor Day", 2015): "2015-09-07",
    ("Labor Day", 2016): "2016-09-05",
    ("Labor Day", 2017): "2017-09-04",
}

SQL = """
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
"""

SQL_FILE.write_text(SQL, encoding="utf-8")

with sqlite3.connect(DB) as con:
    con.row_factory = sqlite3.Row
    rows = con.execute(SQL).fetchall()

fieldnames = [
    "holiday", "year", "average_temperature_celsius",
    "minimum_temperature_celsius", "maximum_temperature_celsius",
    "average_traffic_volume", "record_count", "dates_with_records",
    "missing_dates", "year_on_year_temperature_change_celsius",
]

with CSV_FILE.open("w", newline="", encoding="utf-8") as output:
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    found = {(row["holiday"], row["year"]): row for row in rows}

    # Missing dates are the holiday calendar dates having no valid records.
    for (holiday, year), date_text in HOLIDAY_DATES.items():
        row = found.get((holiday, year))
        if row:
            data = dict(row)
            data["missing_dates"] = "" if row["dates_with_records"] else date_text
        else:
            data = {name: None for name in fieldnames}
            data.update({"holiday": holiday, "year": year, "missing_dates": date_text})
        writer.writerow(data)
