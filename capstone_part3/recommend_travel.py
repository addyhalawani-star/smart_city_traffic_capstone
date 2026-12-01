"""Recommend a lower-traffic historical departure window from processed data.

Example:
    python capstone_part3/recommend_travel.py --day-type weekday \
        --weather Rain --departure-range 07:00-11:00

The source dataset does not identify travel direction, so recommendations are
historical patterns in the available Metro Interstate Traffic Volume data, not
verified westbound-only or real-time I-94 forecasts.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_PATH = PROJECT_DIR / "capstone_part2" / "processed_traffic.csv"
THRESHOLDS_PATH = BASE_DIR / "results" / "feature_definitions_and_thresholds.json"
LOG_PATH = BASE_DIR / "ml_pipeline.log"
LOGGER = logging.getLogger("recommend_travel")
MIN_WEATHER_OBSERVATIONS = 20


def configure_logging() -> None:
	"""Match the project CLI's console and append-only file logging convention."""
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s %(levelname)s %(name)s %(message)s",
		handlers=[
			logging.StreamHandler(sys.stderr),
			logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
		],
		force=True,
	)


def _normalise_name(value: Any) -> str:
	return "".join(character for character in str(value).strip().lower() if character.isalnum())


def find_column(frame: pd.DataFrame, options: tuple[str, ...]) -> str | None:
	"""Find a column case-insensitively while ignoring spaces and underscores."""
	lookup = {_normalise_name(column): column for column in frame.columns}
	return next((lookup[_normalise_name(name)] for name in options if _normalise_name(name) in lookup), None)


def _weekend_flags(values: pd.Series, timestamps: pd.Series) -> pd.Series:
	"""Parse the processed flag, deriving missing values from each timestamp."""
	text = values.astype("string").str.strip().str.lower()
	parsed = pd.to_numeric(values, errors="coerce")
	parsed = parsed.where(parsed.isin([0, 1]))
	parsed = parsed.mask(text.isin(["true", "yes", "weekend"]), 1)
	parsed = parsed.mask(text.isin(["false", "no", "weekday"]), 0)
	derived = timestamps.dt.dayofweek.ge(5).astype(float)
	return parsed.fillna(derived).astype(bool)


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
	"""Load and validate traffic rows using Part 2's processed data fields."""
	if not path.is_file():
		raise FileNotFoundError(f"Processed traffic dataset not found: {path}")
	try:
		raw = pd.read_csv(path)
	except pd.errors.EmptyDataError as error:
		raise ValueError("The processed traffic dataset is empty.") from error

	timestamp_column = find_column(raw, ("date_time", "datetime", "timestamp"))
	traffic_column = find_column(raw, ("traffic_volume", "traffic volume"))
	if timestamp_column is None or traffic_column is None:
		raise ValueError("Dataset must contain date_time and traffic_volume columns.")
	weather_column = find_column(raw, ("weather_main", "weather"))
	weekend_column = find_column(raw, ("is_weekend", "weekend_flag", "weekend"))

	timestamps = pd.to_datetime(raw[timestamp_column], errors="coerce")
	traffic = pd.to_numeric(raw[traffic_column], errors="coerce")
	work = pd.DataFrame({
		"timestamp": timestamps,
		"traffic_volume": traffic,
		"is_weekend": (
			_weekend_flags(raw[weekend_column], timestamps)
			if weekend_column
			else timestamps.dt.dayofweek.ge(5)
		),
		"weather": (
			raw[weather_column].fillna("").astype(str).str.strip().str.casefold()
			if weather_column
			else ""
		),
	}).replace([np.inf, -np.inf], np.nan)
	work = work.dropna(subset=["timestamp", "traffic_volume"])
	work = work.loc[work["traffic_volume"].ge(0)].copy()
	work["timestamp"] = work["timestamp"].dt.floor("h")
	work["departure_hour"] = work["timestamp"].dt.hour
	if work.empty:
		raise ValueError("No valid timestamp and traffic_volume observations were found.")
	metadata = {
		"valid_rows": len(work),
		"distinct_timestamps": int(work["timestamp"].nunique()),
		"weather_column": weather_column,
		"weekend_column": weekend_column,
		"direction_column": find_column(raw, ("direction", "travel_direction", "road_direction")),
		"road_column": find_column(raw, ("road", "road_name", "highway", "corridor")),
	}
	return work, metadata


def parse_departure_range(value: str) -> tuple[list[int], int, int]:
	"""Parse an exclusive-end range such as 07:00-11:00 into start hours."""
	parts = value.split("-")
	if len(parts) != 2:
		raise ValueError("Departure range must use HH:MM-HH:MM format.")
	try:
		start = datetime.strptime(parts[0].strip(), "%H:%M")
		end = datetime.strptime(parts[1].strip(), "%H:%M")
	except ValueError as error:
		raise ValueError("Departure range must contain valid 24-hour HH:MM times.") from error
	if start.minute or end.minute:
		raise ValueError("Hourly data requires whole-hour range boundaries, for example 07:00-11:00.")
	start_hour = start.hour
	end_hour = end.hour
	if start_hour == end_hour:
		raise ValueError("Departure range must span at least one hour.")
	if end_hour > start_hour:
		hours = list(range(start_hour, end_hour))
	else:
		hours = [*range(start_hour, 24), *range(0, end_hour)]
	return hours, start_hour, end_hour


def format_hour(hour: int) -> str:
	return f"{hour:02d}:00"


def format_window(hour: int) -> str:
	return f"{format_hour(hour)}-{format_hour((hour + 1) % 24)}"


def _load_congestion_thresholds() -> tuple[float, float, float] | None:
	"""Reuse Task 2's saved training-quartile thresholds where available."""
	try:
		contents = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
		values = contents["congestion_thresholds_from_training_only"]
		thresholds = (float(values["q25"]), float(values["q50"]), float(values["q75"]))
		if thresholds[0] <= thresholds[1] <= thresholds[2]:
			return thresholds
	except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
		LOGGER.warning("Task 2 congestion thresholds unavailable: %s", error)
	return None


def _congestion_label(
	traffic: float,
	thresholds: tuple[float, float, float] | None,
) -> str | None:
	if thresholds is None:
		return None
	if traffic <= thresholds[0]:
		return "Low"
	if traffic <= thresholds[1]:
		return "Medium"
	if traffic <= thresholds[2]:
		return "High"
	return "Severe"


def _rank_windows(
	eligible_rows: pd.DataFrame,
	departure_hours: list[int],
) -> pd.DataFrame:
	"""Aggregate each timestamp once, then rank its hourly mean by start hour."""
	if eligible_rows.empty:
		return pd.DataFrame(columns=["departure_hour", "mean_vehicles_per_hour", "observations"])
	per_timestamp = (
		eligible_rows.groupby("timestamp", as_index=False, sort=True)
		.agg(traffic_volume=("traffic_volume", "mean"))
	)
	per_timestamp["departure_hour"] = per_timestamp["timestamp"].dt.hour
	per_timestamp = per_timestamp.loc[per_timestamp["departure_hour"].isin(departure_hours)]
	ranked = (
		per_timestamp.groupby("departure_hour", as_index=False, sort=True)
		.agg(
			mean_vehicles_per_hour=("traffic_volume", "mean"),
			observations=("timestamp", "nunique"),
		)
		.sort_values(["mean_vehicles_per_hour", "departure_hour"], ascending=[True, True])
		.reset_index(drop=True)
	)
	return ranked


def recommend(
	data: pd.DataFrame,
	metadata: dict[str, Any],
	day_type: str,
	departure_hours: list[int],
	weather: str | None,
) -> tuple[pd.DataFrame, str | None, str | None]:
	"""Rank available windows and explicitly fall back for sparse weather data."""
	weekend = day_type == "weekend"
	day_rows = data.loc[data["is_weekend"].eq(weekend)]
	day_range_rows = day_rows.loc[day_rows["departure_hour"].isin(departure_hours)]
	if day_range_rows.empty:
		return _rank_windows(day_range_rows, departure_hours), None, None

	weather_notice: str | None = None
	weather_used: str | None = weather
	eligible_rows = day_range_rows
	if weather:
		if metadata["weather_column"] is None:
			weather_notice = (
				f"Weather condition '{weather}' cannot be filtered because the dataset has no weather column; "
				"using all available weather observations instead."
			)
			weather_used = None
		else:
			weather_key = weather.strip().casefold()
			weather_rows = day_range_rows.loc[day_range_rows["weather"].eq(weather_key)]
			weather_count = int(weather_rows["timestamp"].nunique())
			if weather_count < MIN_WEATHER_OBSERVATIONS:
				weather_notice = (
					f"Weather condition '{weather}' has only {weather_count} distinct hourly observations "
					f"for this day type and departure range (minimum {MIN_WEATHER_OBSERVATIONS}); "
					"falling back to all available weather observations."
				)
				weather_used = None
			else:
				eligible_rows = weather_rows

	ranked = _rank_windows(eligible_rows, departure_hours)
	missing_hours = sorted(set(departure_hours) - set(ranked["departure_hour"].astype(int)))
	coverage_notice = None
	if missing_hours and weather_used:
		missing = ", ".join(format_window(hour) for hour in missing_hours)
		coverage_notice = (
			f"No matching '{weather_used}' observations were available for {missing}; "
			"those windows were omitted rather than estimated from unrelated weather."
		)
	return ranked, weather_notice, coverage_notice


def print_recommendation(
	ranked: pd.DataFrame,
	day_type: str,
	weather: str | None,
	weather_used: str | None,
	weather_notice: str | None,
	coverage_notice: str | None,
	start_hour: int,
	end_hour: int,
	thresholds: tuple[float, float, float] | None,
	metadata: dict[str, Any],
) -> None:
	print("Historical I-94 travel window comparison")
	print("Estimates describe historical patterns, not live traffic or a forecast.")
	print("The source dataset does not identify roadway direction or corridor, so results are not verified westbound-only.")
	print(
		f"Conditions: {day_type}; weather={weather_used if weather_used else 'all available'}; "
		f"departure range {format_hour(start_hour)}-{format_hour(end_hour)}."
	)
	if weather_notice:
		print(f"Weather fallback: {weather_notice}")
	if coverage_notice:
		print(f"Weather coverage: {coverage_notice}")
	if metadata["weekend_column"] is None:
		print("Day-type note: weekend/weekday was derived from the timestamp because is_weekend was absent.")
	if ranked.empty:
		print("No eligible observations were found for these conditions and departure range.")
		return

	print("\nRanked one-hour windows (lower historical mean first):")
	for rank, row in enumerate(ranked.itertuples(index=False), start=1):
		print(
			f"{rank}. {format_window(int(row.departure_hour))}: "
			f"{row.mean_vehicles_per_hour:,.1f} vehicles/hour "
			f"(n={int(row.observations)} distinct hourly observations)"
		)

	best = ranked.iloc[0]
	busiest = ranked.sort_values(
		["mean_vehicles_per_hour", "departure_hour"], ascending=[False, True]
	).iloc[0]
	best_mean = float(best["mean_vehicles_per_hour"])
	busiest_mean = float(busiest["mean_vehicles_per_hour"])
	if int(best["departure_hour"]) == int(busiest["departure_hour"]):
		comparison = "It is also the busiest eligible window in this range."
	else:
		difference = busiest_mean - best_mean
		percent = 100 * difference / busiest_mean if busiest_mean else 0.0
		comparison = (
			f"That is {difference:,.1f} fewer vehicles/hour ({percent:.1f}% lower) than the "
			f"busiest eligible window, {format_window(int(busiest['departure_hour']))} "
			f"at {busiest_mean:,.1f} vehicles/hour (n={int(busiest['observations'])})."
		)
	print(
		f"\nRecommendation: for a {day_type} trip, the lowest historical mean is "
		f"{format_window(int(best['departure_hour']))}, at {best_mean:,.1f} vehicles/hour "
		f"from {int(best['observations'])} distinct hourly observations. {comparison}"
	)
	category = _congestion_label(best_mean, thresholds)
	if category and thresholds:
		print(
			f"Task 2 context: this mean falls in the {category} quartile category "
			f"(Low <= {thresholds[0]:,.0f}; Medium <= {thresholds[1]:,.0f}; "
			f"High <= {thresholds[2]:,.0f}; Severe > {thresholds[2]:,.0f})."
		)
	if not metadata["direction_column"] and not metadata["road_column"]:
		print("Scope limitation: traffic is aggregated dataset history; no direction or road identifier is available.")


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		description="Rank historical one-hour traffic windows for a weekday or weekend departure."
	)
	parser.add_argument("--day-type", required=True, choices=("weekday", "weekend"))
	parser.add_argument(
		"--weather",
		help="Optional exact weather_main condition, such as Rain, Clear, or Snow.",
	)
	parser.add_argument(
		"--departure-range",
		required=True,
		metavar="HH:MM-HH:MM",
		help="Preferred time range; the ending boundary is exclusive (07:00-11:00 compares 07:00-08:00 through 10:00-11:00).",
	)
	return parser


def main(argv: list[str] | None = None) -> int:
	configure_logging()
	parser = build_parser()
	args = parser.parse_args(argv)
	try:
		departure_hours, start_hour, end_hour = parse_departure_range(args.departure_range)
		data, metadata = load_data()
		thresholds = _load_congestion_thresholds()
		if metadata["direction_column"] is None and metadata["road_column"] is None:
			LOGGER.warning("No road/direction field exists; recommendations are not westbound-specific.")
		ranked, weather_notice, coverage_notice = recommend(
			data,
			metadata,
			args.day_type,
			departure_hours,
			args.weather,
		)
		LOGGER.info(
			"Ranked %d eligible hourly windows for %s (%d valid data rows)",
			len(ranked), args.day_type, metadata["valid_rows"],
		)
		if weather_notice:
			LOGGER.warning("%s", weather_notice)
		if coverage_notice:
			LOGGER.warning("%s", coverage_notice)
		print_recommendation(
			ranked,
			args.day_type,
			args.weather,
			args.weather if args.weather and not weather_notice else None,
			weather_notice,
			coverage_notice,
			start_hour,
			end_hour,
			thresholds,
			metadata,
		)
		return 0 if not ranked.empty else 1
	except (FileNotFoundError, ValueError) as error:
		LOGGER.error("Unable to generate travel recommendation: %s", error)
		print(f"Error: {error}", file=sys.stderr)
		return 2


if __name__ == "__main__":
	raise SystemExit(main())