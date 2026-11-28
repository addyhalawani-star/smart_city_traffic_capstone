"""
Annual traffic analysis for NUS Smart City Traffic Capstone, Part 1 Task 1.2.

This script reads data/traffic.db, runs a set of SQL queries, prints the
results, saves the queries as annual_traffic.sql, and exports the results as
annual_traffic_results.csv. It does not change the traffic table.
"""

import csv
import sqlite3
from pathlib import Path


# Work out paths relative to this project so the script is easy to run from
# either the project folder or this part1_data_analytics folder.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DB_PATH = PROJECT_DIR / "data" / "traffic.db"
SQL_PATH = SCRIPT_DIR / "annual_traffic.sql"
CSV_PATH = SCRIPT_DIR / "annual_traffic_results.csv"


def quote_identifier(name):
    """Return a SQLite identifier with quotes safely escaped."""
    return '"' + name.replace('"', '""') + '"'


def find_column(cursor, preferred_names):
    """Find a likely date or traffic column from the actual table schema."""
    columns = [row[1] for row in cursor.execute("PRAGMA table_info(traffic)")]
    lower_to_actual = {name.lower(): name for name in columns}

    for name in preferred_names:
        if name in lower_to_actual:
            return lower_to_actual[name]

    # Fall back to any column containing one of the preferred words.
    for name in preferred_names:
        for column in columns:
            if name in column.lower():
                return column
    return None


def run_query(cursor, sql):
    """Run a SQL query and return its column names and rows."""
    cursor.execute(sql)
    names = [description[0] for description in cursor.description]
    return names, cursor.fetchall()


def write_csv(sections):
    """Write named result sections into one CSV file."""
    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        for title, headers, rows in sections:
            writer.writerow([title])
            writer.writerow(headers)
            for row in rows:
                writer.writerow(row)
            writer.writerow([])


def print_section(title, headers, rows):
    """Print a beginner-friendly result table."""
    print("\n" + title)
    print(" | ".join(headers))
    print("-" * (4 + sum(len(header) for header in headers)))
    for row in rows:
        print(" | ".join("-" if value is None else str(value) for value in row))


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError("Database not found: {}".format(DB_PATH))

    connection = sqlite3.connect(str(DB_PATH))
    cursor = connection.cursor()

    date_column = find_column(cursor, ["date_time", "datetime", "timestamp", "time", "date"])
    traffic_column = find_column(cursor, ["traffic_volume", "traffic", "volume"])

    if date_column is None or traffic_column is None:
        raise RuntimeError(
            "Could not find date and traffic columns in traffic table. "
            "Available columns: {}".format(
                [row[1] for row in cursor.execute("PRAGMA table_info(traffic)")]
            )
        )

    date_sql = quote_identifier(date_column)
    traffic_sql = quote_identifier(traffic_column)

    total_sql = "SELECT COUNT(*) AS total_records FROM traffic;"

    annual_sql = """
SELECT CAST(strftime('%Y', {date_col}) AS INTEGER) AS year,
       SUM({traffic_col}) AS annual_traffic_volume,
       COUNT(*) AS record_count
FROM traffic
WHERE CAST(strftime('%Y', {date_col}) AS INTEGER) BETWEEN 2012 AND 2017
GROUP BY strftime('%Y', {date_col})
ORDER BY year;
""".format(date_col=date_sql, traffic_col=traffic_sql)

    yoy_sql = """
WITH annual AS (
    SELECT CAST(strftime('%Y', {date_col}) AS INTEGER) AS year,
           SUM({traffic_col}) AS traffic_volume
    FROM traffic
    WHERE CAST(strftime('%Y', {date_col}) AS INTEGER) BETWEEN 2012 AND 2017
    GROUP BY strftime('%Y', {date_col})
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
""".format(date_col=date_sql, traffic_col=traffic_sql)

    summary_sql = """
SELECT CAST(strftime('%Y', {date_col}) AS INTEGER) AS year,
       COUNT(*) AS record_count,
       COUNT(DISTINCT {date_col}) AS unique_hourly_timestamps,
       ROUND(AVG({traffic_col}), 2) AS average_traffic_volume
FROM traffic
WHERE CAST(strftime('%Y', {date_col}) AS INTEGER) BETWEEN 2012 AND 2017
GROUP BY strftime('%Y', {date_col})
ORDER BY year;
""".format(date_col=date_sql, traffic_col=traffic_sql)

    incomplete_sql = """
WITH hourly AS (
    SELECT CAST(strftime('%Y', {date_col}) AS INTEGER) AS year,
           COUNT(DISTINCT {date_col}) AS unique_timestamps,
           COUNT(*) AS record_count,
           COUNT(*) - COUNT(DISTINCT {date_col}) AS repeated_timestamp_extra_records
    FROM traffic
    WHERE CAST(strftime('%Y', {date_col}) AS INTEGER) BETWEEN 2012 AND 2017
    GROUP BY strftime('%Y', {date_col})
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
""".format(date_col=date_sql)

    repeated_sql = """
SELECT {date_col} AS timestamp,
       COUNT(*) AS repeated_record_count
FROM traffic
WHERE CAST(strftime('%Y', {date_col}) AS INTEGER) BETWEEN 2012 AND 2017
GROUP BY {date_col}
HAVING COUNT(*) > 1
ORDER BY repeated_record_count DESC, timestamp;
""".format(date_col=date_sql)

    sql_text = """-- Annual Traffic SQL Queries
-- Date column: {date_col}
-- Traffic column: {traffic_col}

-- 1. Verify the total number of records.
{total_sql}

-- 2. Total annual traffic volume for 2012-2017.
{annual_sql}

-- 3. Year-on-year absolute and percentage changes.
{yoy_sql}

-- 4. Record count, unique hourly timestamps and average volume for each year.
{summary_sql}

-- 5. Incomplete years.
-- Incomplete means fewer unique timestamps than the 8760/8784 hours in a year.
{incomplete_sql}

-- 6. Repeated timestamps.
{repeated_sql}
""".format(
        date_col=date_column,
        traffic_col=traffic_column,
        total_sql=total_sql,
        annual_sql=annual_sql.strip(),
        yoy_sql=yoy_sql.strip(),
        summary_sql=summary_sql.strip(),
        incomplete_sql=incomplete_sql.strip(),
        repeated_sql=repeated_sql.strip(),
    )
    SQL_PATH.write_text(sql_text, encoding="utf-8")

    sections = []
    names, rows = run_query(cursor, total_sql)
    sections.append(("TOTAL RECORDS", names, rows))
    print_section("Total records", names, rows)

    names, rows = run_query(cursor, annual_sql)
    sections.append(("ANNUAL TRAFFIC 2012-2017", names, rows))
    print_section("Annual traffic volume", names, rows)

    names, yoy_rows = run_query(cursor, yoy_sql)
    sections.append(("YEAR-ON-YEAR CHANGES", names, yoy_rows))
    print_section("Year-on-year changes", names, yoy_rows)

    names, summary_rows = run_query(cursor, summary_sql)
    sections.append(("YEARLY SUMMARY", names, summary_rows))
    print_section("Yearly summary", names, summary_rows)

    names, incomplete_rows = run_query(cursor, incomplete_sql)
    sections.append(("INCOMPLETE YEARS", names, incomplete_rows))
    print_section("Incomplete years and repeated records", names, incomplete_rows)

    names, repeated_rows = run_query(cursor, repeated_sql)
    sections.append(("REPEATED TIMESTAMPS", names, repeated_rows))
    print_section("Repeated timestamps", names, repeated_rows)

    write_csv(sections)

    # Print two observations from the actual query results.
    if len(yoy_rows) > 1:
        valid_changes = [row for row in yoy_rows if row[2] is not None]
        if valid_changes:
            biggest_increase = max(valid_changes, key=lambda row: row[3])
            biggest_decrease = min(valid_changes, key=lambda row: row[3])
            print("\nObservations")
            print("1. {} had the largest year-on-year increase: {}% absolute change {}.".format(
                biggest_increase[0], biggest_increase[3], biggest_increase[2]
            ))
            print("2. {} had the largest year-on-year decrease: {}% absolute change {}.".format(
                biggest_decrease[0], biggest_decrease[3], biggest_decrease[2]
            ))

    incomplete_count = sum(1 for row in incomplete_rows if row[4] == "Incomplete")
    print("3. {} of the 2012-2017 years are incomplete; {} timestamp value(s) have repeats.".format(
        incomplete_count, len(repeated_rows)
    ))

    print("\nSQL queries saved to: {}".format(SQL_PATH))
    print("CSV results saved to: {}".format(CSV_PATH))

    connection.close()


if __name__ == "__main__":
    main()
