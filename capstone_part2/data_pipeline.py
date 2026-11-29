"""Clean the Metro Interstate Traffic Volume dataset."""

import logging
from pathlib import Path
from typing import Tuple

import pandas as pd


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "Metro_Interstate_Traffic_Volume (1).csv"
OUTPUT_PATH = Path(__file__).resolve().parent / "cleaned_traffic.csv"


def load_dataset(path: Path = INPUT_PATH) -> pd.DataFrame:
	"""Load the source CSV without changing the original file."""
	try:
		# Do not let pandas interpret the holiday label "None" as a null value.
		return pd.read_csv(
			path,
			keep_default_na=False,
			na_values=["", "NA", "N/A", "null"],
		)
	except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
		LOGGER.exception("Unable to load source dataset: %s", path)
		raise RuntimeError(f"Failed to load dataset: {path}") from exc


def report_dataset(df: pd.DataFrame, label: str) -> None:
	"""Display and log dataset dimensions and missing values."""
	missing = df.isna().sum()
	print(f"{label} dimensions (rows, columns): {df.shape}")
	print(f"{label} missing values by column:\n{missing.to_string()}")
	LOGGER.info("%s dimensions (rows, columns): %s", label, df.shape)
	LOGGER.info("%s missing values by column:\n%s", label, missing.to_string())


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
	"""Return a cleaned copy of the input traffic dataframe."""
	cleaned = df.copy()
	required = {"date_time", "traffic_volume"}
	missing_columns = required.difference(cleaned.columns)
	if missing_columns:
		raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

	report_dataset(cleaned, "Source dataset")

	# Keep the literal holiday category "None" intact.
	if "holiday" in cleaned.columns:
		cleaned["holiday"] = cleaned["holiday"].astype("string")

	cleaned["date_time"] = pd.to_datetime(cleaned["date_time"], errors="coerce")

	# Convert the dataset's measurement and traffic fields to numeric types.
	numeric_columns = [
		"temp",
		"rain_1h",
		"snow_1h",
		"clouds_all",
		"traffic_volume",
	]
	for column in numeric_columns:
		if column in cleaned.columns:
			cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

	original_count = len(cleaned)
	cleaned = cleaned.drop_duplicates().copy()
	LOGGER.info("Removed %d exact duplicate rows", original_count - len(cleaned))

	# Temperatures below absolute zero and negative rainfall are invalid.
	invalid_masks = {}
	if "temp" in cleaned.columns:
		invalid_masks["temp"] = cleaned["temp"].notna() & (cleaned["temp"] < 0)
	if "rain_1h" in cleaned.columns:
		invalid_masks["rain_1h"] = cleaned["rain_1h"].notna() & (
			cleaned["rain_1h"] < 0
		)
	for column, mask in invalid_masks.items():
		LOGGER.info("Invalid negative %s values: %d", column, int(mask.sum()))

	valid = cleaned["date_time"].notna()
	valid &= cleaned["traffic_volume"].notna() & (cleaned["traffic_volume"] >= 0)
	for mask in invalid_masks.values():
		valid &= ~mask

	removed_count = len(cleaned) - int(valid.sum())
	cleaned = cleaned.loc[valid].copy()
	LOGGER.info(
		"Removed %d rows with invalid timestamps, traffic volumes, temperature, or rainfall",
		removed_count,
	)

	cleaned = cleaned.sort_values("date_time", kind="stable").reset_index(drop=True)
	report_dataset(cleaned, "Cleaned dataset")
	return cleaned


def save_dataset(df: pd.DataFrame, path: Path = OUTPUT_PATH) -> None:
	"""Save cleaned data to CSV, creating the output directory if required."""
	try:
		path.parent.mkdir(parents=True, exist_ok=True)
		df.to_csv(path, index=False)
		LOGGER.info("Saved cleaned dataset to %s", path)
	except OSError as exc:
		LOGGER.exception("Unable to save cleaned dataset: %s", path)
		raise RuntimeError(f"Failed to save cleaned dataset: {path}") from exc


def run_pipeline(
	input_path: Path = INPUT_PATH,
	output_path: Path = OUTPUT_PATH,
) -> Tuple[pd.DataFrame, Path]:
	"""Load, clean, and save the dataset; return the result and output path."""
	source = load_dataset(Path(input_path))
	cleaned = clean_dataset(source)
	destination = Path(output_path)
	save_dataset(cleaned, destination)
	return cleaned, destination


if __name__ == "__main__":
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s %(levelname)s %(name)s: %(message)s",
	)
	run_pipeline()
