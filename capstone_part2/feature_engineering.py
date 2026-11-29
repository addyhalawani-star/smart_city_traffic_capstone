"""Feature engineering for the Smart City Traffic Intelligence project.

This script reads the cleaned traffic data, adds calendar and weather features,
and writes an independent processed dataset.  It never modifies the source file
and never derives any feature from ``traffic_volume``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)

# Fixed physical ranges for normalization.  These values are deliberately not
# learned from the dataset, so feature scaling is reproducible and leak-free.
TEMP_CELSIUS_RANGE = (-40.0, 50.0)
CLOUDS_ALL_RANGE = (0.0, 100.0)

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
    "hour_sin",
    "hour_cos",
    "temp_celsius_normalized",
    "clouds_all_normalized",
]

TARGET_COLUMN = "congestion_category"


def configure_logging() -> None:
    """Configure console and pipeline-file logging at the entry point."""
    base_dir = Path(__file__).resolve().parent
    log_path = base_dir / "pipeline.log"
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # Entry-point setup: avoid duplicate handlers on repeated execution.
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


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

    # Cyclical representation keeps 23:00 close to 00:00.
    hour_for_cycle = engineered["hour"].astype("Float64")
    engineered["hour_sin"] = (np.sin(2 * np.pi * hour_for_cycle / 24)).astype("Float64")
    engineered["hour_cos"] = (np.cos(2 * np.pi * hour_for_cycle / 24)).astype("Float64")

    # One-hot encode weather_main while retaining the original source column.
    if "weather_main" in engineered.columns:
        weather = engineered["weather_main"].fillna("Unknown")
        weather_dummies = pd.get_dummies(
            weather,
            prefix="weather_main",
            dtype="Int64",
        )
        engineered = pd.concat([engineered, weather_dummies], axis=1)
    else:
        LOGGER.warning("'weather_main' column was not found; no weather dummy columns were created.")

    # Normalize using documented, fixed physical ranges, with clipping outside range.
    temp_numeric = pd.to_numeric(engineered["temp_celsius"], errors="coerce")
    temp_low, temp_high = TEMP_CELSIUS_RANGE
    engineered["temp_celsius_normalized"] = (
        ((temp_numeric - temp_low) / (temp_high - temp_low)).clip(0, 1).astype("Float64")
    )

    if "clouds_all" in engineered.columns:
        clouds_numeric = pd.to_numeric(engineered["clouds_all"], errors="coerce")
    else:
        LOGGER.warning("'clouds_all' column was not found; normalized cloud values will be NaN.")
        clouds_numeric = pd.Series(pd.NA, index=engineered.index, dtype="Float64")
    clouds_low, clouds_high = CLOUDS_ALL_RANGE
    engineered["clouds_all_normalized"] = (
        ((clouds_numeric - clouds_low) / (clouds_high - clouds_low)).clip(0, 1).astype("Float64")
    )

    # Data-driven target: thresholds are the 33rd and 67th percentiles of
    # traffic_volume. It is an output target and is never used as an input feature.
    if "traffic_volume" in engineered.columns:
        traffic_numeric = pd.to_numeric(engineered["traffic_volume"], errors="coerce")
        valid_traffic = traffic_numeric.dropna()
        if valid_traffic.empty:
            low_threshold = np.nan
            high_threshold = np.nan
        else:
            low_threshold = float(valid_traffic.quantile(0.33))
            high_threshold = float(valid_traffic.quantile(0.67))

        LOGGER.debug(
            "Congestion thresholds (33rd/67th percentiles): Low <= %.6f, "
            "Medium <= %.6f, High > %.6f",
            low_threshold,
            high_threshold,
            high_threshold,
        )

        category = pd.Series(pd.NA, index=engineered.index, dtype="object")
        category.loc[traffic_numeric < low_threshold] = "Low"
        category.loc[traffic_numeric >= low_threshold] = "Medium"
        category.loc[traffic_numeric > high_threshold] = "High"
        category.loc[traffic_numeric.isna()] = pd.NA
        engineered[TARGET_COLUMN] = category
    else:
        LOGGER.warning("'traffic_volume' column was not found; congestion_category will be missing.")
        LOGGER.debug("Congestion thresholds unavailable: traffic_volume is missing")
        engineered[TARGET_COLUMN] = pd.Series(pd.NA, index=engineered.index, dtype="object")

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
    """Load cleaned data, engineer features, log a preview, and save output."""
    configure_logging()

    base_dir = Path(__file__).resolve().parent
    input_path = base_dir / "cleaned_traffic.csv"
    output_path = base_dir / "processed_traffic.csv"

    try:
        LOGGER.info("Loading cleaned dataset from %s", input_path)
        traffic = pd.read_csv(input_path)
        LOGGER.info(
            "Dataset dimensions before feature engineering: %d rows x %d columns",
            traffic.shape[0],
            traffic.shape[1],
        )

        if "traffic_volume" not in traffic.columns:
            LOGGER.warning("'traffic_volume' column was not found in the input dataset.")

        processed = engineer_features(traffic)
        LOGGER.info(
            "Dataset dimensions after feature engineering: %d rows x %d columns",
            processed.shape[0],
            processed.shape[1],
        )

        # Missing calendar values are already represented by pandas NA/NaN.
        report_missing_values(processed)
        processed.to_csv(output_path, index=False)
        LOGGER.info("Saved processed dataset to %s", output_path)

        preview_columns = [name for name in ENGINEERED_COLUMNS if name in processed.columns]
        LOGGER.info(
            "First five rows of newly engineered features:\n%s",
            processed[preview_columns].head(5).to_string(index=False),
        )

    except FileNotFoundError:
        LOGGER.exception("Input dataset was not found: %s", input_path)
        raise
    except (KeyError, TypeError, pd.errors.ParserError, OSError):
        LOGGER.exception("Feature engineering failed")
        raise


if __name__ == "__main__":
    main()
