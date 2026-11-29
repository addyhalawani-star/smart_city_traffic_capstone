"""Feature engineering for the Smart City Traffic Intelligence project.

This script reads the cleaned traffic data, adds calendar and weather features,
and writes an independent processed dataset.  It never modifies the source file
and never derives any feature from ``traffic_volume``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
LOGGER = logging.getLogger(__name__)

ENGINEERED_COLUMNS = [
    "hour",
    "day_of_week",
    "day_name",
    "month",
    "year",
    "is_weekend",
    "is_rush_hour",
    "is_holiday",
    "temp_celsius",
]


def find_datetime_column(data: pd.DataFrame) -> str:
    """Locate and return the timestamp column in the cleaned dataset."""
    preferred = (
        "date_time",
        "datetime",
        "timestamp",
        "date",
        "observation_time",
    )

    for name in preferred:
        if name in data.columns:
            return name

    # Also recognize timestamp names that do not exactly match a preferred name.
    for name in data.columns:
        lowered = str(name).lower()
        if "time" in lowered or "date" in lowered:
            return str(name)

    raise KeyError(
        "No date/time column was found. Expected a column such as "
        "'date_time', 'datetime', 'timestamp', or 'date'."
    )


def find_temperature_column(data: pd.DataFrame) -> Optional[str]:
    """Locate a Kelvin temperature column, if one is present."""
    preferred = (
        "temp_kelvin",
        "temperature_kelvin",
        "temp",
        "temperature",
    )

    normalized = {str(name).lower(): name for name in data.columns}
    for name in preferred:
        if name in normalized:
            return str(normalized[name])

    for name in data.columns:
        lowered = str(name).lower()
        if ("temp" in lowered or "temperature" in lowered) and "kelvin" in lowered:
            return str(name)

    LOGGER.warning("No Kelvin temperature column was found; 'temp_celsius' will be NaN.")
    return None


def get_public_holidays(years: Iterable[int]) -> pd.DatetimeIndex:
    """Build a US public-holiday calendar for the observed years.

    pandas' calendar is used to avoid adding a new runtime dependency.  The
    calendar includes commonly observed US federal holidays.
    """
    valid_years = sorted({int(year) for year in years if pd.notna(year)})
    if not valid_years:
        return pd.DatetimeIndex([])

    try:
        from pandas.tseries.holiday import USFederalHolidayCalendar

        start = pd.Timestamp(year=min(valid_years), month=1, day=1)
        end = pd.Timestamp(year=max(valid_years), month=12, day=31)
        return USFederalHolidayCalendar().holidays(start=start, end=end)
    except (ImportError, TypeError, ValueError) as exc:
        LOGGER.warning("Could not construct the public-holiday calendar: %s", exc)
        return pd.DatetimeIndex([])


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add the required calendar and temperature features to a copy."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        LOGGER.warning("The input dataset has no rows.")

    engineered = data.copy()

    # Parse the observation date/time. Invalid values are preserved as missing.
    datetime_column = find_datetime_column(engineered)
    observation_time = pd.to_datetime(engineered[datetime_column], errors="coerce")

    engineered["hour"] = observation_time.dt.hour
    engineered["day_of_week"] = observation_time.dt.dayofweek
    engineered["day_name"] = observation_time.dt.day_name()
    engineered["month"] = observation_time.dt.month
    engineered["year"] = observation_time.dt.year

    # Saturday and Sunday have day-of-week values 6 and 5, respectively.
    engineered["is_weekend"] = engineered["day_of_week"].isin([5, 6]).astype("Int64")

    # Missing values must not accidentally match the rush-hour condition.
    morning = engineered["hour"].between(7, 9, inclusive="both")
    evening = engineered["hour"].between(16, 18, inclusive="both")
    weekday = engineered["day_of_week"].between(0, 4, inclusive="both")
    engineered["is_rush_hour"] = ((weekday & (morning | evening))).astype("Int64")

    # US federal holidays are normalized to dates for exact calendar matching.
    holiday_dates = get_public_holidays(engineered["year"])
    observation_dates = observation_time.dt.normalize()
    engineered["is_holiday"] = observation_dates.isin(holiday_dates).astype("Int64")

    # Convert physically valid Kelvin values (greater than zero) to Celsius.
    temperature_column = find_temperature_column(engineered)
    if temperature_column is None:
        engineered["temp_celsius"] = pd.Series(pd.NA, index=engineered.index, dtype="Float64")
    else:
        kelvin = pd.to_numeric(engineered[temperature_column], errors="coerce")
        valid_kelvin = kelvin.where(kelvin > 0)
        engineered["temp_celsius"] = (valid_kelvin - 273.15).astype("Float64")

    return engineered


def report_missing_values(data: pd.DataFrame) -> None:
    """Log missing-value counts for every column with remaining missing data."""
    missing = data.isna().sum()
    missing = missing[missing > 0]

    if missing.empty:
        LOGGER.info("Remaining missing values: none")
    else:
        LOGGER.info("Remaining missing values:\n%s", missing.to_string())


def main() -> None:
    """Load cleaned data, engineer features, print a preview, and save output."""
    base_dir = Path(__file__).resolve().parent
    input_path = base_dir / "cleaned_traffic.csv"
    output_path = base_dir / "processed_traffic.csv"

    try:
        LOGGER.info("Loading cleaned dataset from %s", input_path)
        traffic = pd.read_csv(input_path)

        if "traffic_volume" not in traffic.columns:
            LOGGER.warning("'traffic_volume' column was not found in the input dataset.")

        processed = engineer_features(traffic)

        # Missing calendar values are already represented by pandas NA/NaN.
        report_missing_values(processed)
        processed.to_csv(output_path, index=False)
        LOGGER.info("Saved processed dataset to %s", output_path)

        print(f"Dataset dimensions: {processed.shape[0]} rows x {processed.shape[1]} columns")
        print("First five rows of newly engineered features:")
        print(processed[ENGINEERED_COLUMNS].head(5).to_string(index=False))

    except FileNotFoundError:
        LOGGER.exception("Input dataset was not found: %s", input_path)
        raise
    except (KeyError, TypeError, pd.errors.ParserError, OSError):
        LOGGER.exception("Feature engineering failed")
        raise


if __name__ == "__main__":
    main()
