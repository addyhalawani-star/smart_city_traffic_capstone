"""Serve the saved Task 3 random-forest traffic forecaster and monitor drift.

Run the API from the repository root with:
    uvicorn capstone_part3.traffic_api:app --host 0.0.0.0 --port 8000

Run reproducible drift examples with:
    python capstone_part3/traffic_api.py --monitor-examples
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path
from typing import Annotated, Any

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_PATH = PROJECT_DIR / "capstone_part2" / "processed_traffic.csv"
MODEL_PATH = BASE_DIR / "models" / "traffic_random_forest.joblib"
LOG_PATH = BASE_DIR / "ml_pipeline.log"
LOGGER = logging.getLogger("traffic_api")

SEQUENCE_LENGTH = 24
TRAIN_FRACTION = 0.70
DRIFT_PSI_THRESHOLD = 0.20
DRIFT_BATCH_SIZE = 256
DRIFT_RANDOM_STATE = 42
SOURCE_COMMIT = "fa548e38f7f7d0f63c792c61930fb1f856eaa1d1"
MLFLOW_RUN_ID = "3500533a660041d28e812125105f20cf"
MODEL_VERSION = f"task3-random-forest-{SOURCE_COMMIT[:7]}-{MLFLOW_RUN_ID}"
MODEL_ARTIFACT = "capstone_part3/models/traffic_random_forest.joblib"
FEATURE_NAMES = [f"lag_{lag}h" for lag in range(SEQUENCE_LENGTH, 0, -1)]


def configure_logging() -> None:
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s %(levelname)s %(name)s: %(message)s",
		handlers=[
			logging.StreamHandler(sys.stderr),
			logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
		],
		force=True,
	)


configure_logging()
try:
	MODEL = joblib.load(MODEL_PATH)
except (OSError, EOFError, ValueError) as error:
	LOGGER.exception("Could not load served model from %s", MODEL_PATH)
	raise RuntimeError(f"Could not load traffic model: {MODEL_PATH}") from error
if getattr(MODEL, "n_features_in_", None) != SEQUENCE_LENGTH:
	raise RuntimeError(
		f"Saved model expects {getattr(MODEL, 'n_features_in_', 'unknown')} features, "
		f"but the API contract requires {SEQUENCE_LENGTH}."
	)

app = FastAPI(
	title="I-94 Next-Hour Traffic Predictor",
	version=MODEL_VERSION,
	description=(
		"Predict next-hour traffic volume from 24 consecutive hourly counts. "
		"The model is historical and is not a real-time or direction-specific forecast."
	),
)


class PredictionRequest(BaseModel):
	traffic_counts: Annotated[
		list[float],
		Field(
			min_length=SEQUENCE_LENGTH,
			max_length=SEQUENCE_LENGTH,
			description="24 finite, non-negative hourly traffic counts, oldest first.",
		),
	]

	@field_validator("traffic_counts", mode="before")
	@classmethod
	def reject_boolean_counts(cls, value: Any) -> Any:
		if isinstance(value, list) and any(isinstance(item, bool) for item in value):
			raise ValueError("traffic_counts must contain numeric traffic counts, not booleans.")
		return value

	@field_validator("traffic_counts")
	@classmethod
	def validate_counts(cls, values: list[float]) -> list[float]:
		if any(not math.isfinite(value) for value in values):
			raise ValueError("traffic_counts values must all be finite.")
		if any(value < 0 for value in values):
			raise ValueError("traffic_counts values must be non-negative.")
		return values


class PredictionResponse(BaseModel):
	prediction_vehicles_per_hour: float
	unit: str
	model_version: str
	source_commit: str
	mlflow_run_id: str
	model_artifact: str
	feature_order: str


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
	"""Return the model's next-hour estimate for 24 oldest-to-newest counts."""
	feature_row = np.asarray(request.traffic_counts, dtype=np.float64).reshape(1, SEQUENCE_LENGTH)
	prediction = float(MODEL.predict(feature_row)[0])
	return PredictionResponse(
		prediction_vehicles_per_hour=prediction,
		unit="vehicles/hour",
		model_version=MODEL_VERSION,
		source_commit=SOURCE_COMMIT,
		mlflow_run_id=MLFLOW_RUN_ID,
		model_artifact=MODEL_ARTIFACT,
		feature_order="oldest_to_newest (lag_24h through lag_1h)",
	)


def load_training_reference(path: Path = DATA_PATH) -> tuple[np.ndarray, pd.Timestamp, int]:
	"""Rebuild Task 3's hourly series and chronological training cutoff."""
	if not path.is_file():
		raise FileNotFoundError(f"Processed traffic data not found: {path}")
	raw = pd.read_csv(path)
	column_lookup = {str(column).strip().lower(): column for column in raw.columns}
	timestamp_column = column_lookup.get("date_time") or column_lookup.get("datetime")
	traffic_column = column_lookup.get("traffic_volume")
	if timestamp_column is None or traffic_column is None:
		raise ValueError("Processed data must contain date_time and traffic_volume columns.")
	work = pd.DataFrame({
		"timestamp": pd.to_datetime(raw[timestamp_column], errors="coerce", utc=True),
		"traffic_volume": pd.to_numeric(raw[traffic_column], errors="coerce"),
	}).replace([np.inf, -np.inf], np.nan).dropna()
	hourly = work.groupby("timestamp", sort=True)["traffic_volume"].mean()
	if len(hourly) <= SEQUENCE_LENGTH:
		raise ValueError("Not enough unique timestamps to reconstruct the training period.")

	timestamps = pd.DatetimeIndex(hourly.index)
	breaks = np.flatnonzero(
		np.diff(timestamps.as_unit("ns").asi8) != pd.Timedelta(hours=1).value
	) + 1
	boundaries = np.concatenate(([0], breaks, [len(hourly)]))
	target_positions = [
		np.arange(start + SEQUENCE_LENGTH, stop)
		for start, stop in zip(boundaries[:-1], boundaries[1:])
		if stop - start > SEQUENCE_LENGTH
	]
	if not target_positions:
		raise ValueError("No continuous 24-hour history windows exist in the source data.")
	positions = np.concatenate(target_positions)
	train_count = int(len(positions) * TRAIN_FRACTION)
	if train_count == 0:
		raise ValueError("Could not determine a non-empty training period.")
	cutoff = timestamps[int(positions[train_count - 1])]
	training_reference = hourly.loc[hourly.index <= cutoff].to_numpy(dtype=np.float64)
	if len(training_reference) < DRIFT_BATCH_SIZE:
		raise ValueError("Training-period reference is too small for the drift demonstration.")
	return training_reference, cutoff, len(positions)


def _psi_bin_edges(reference: np.ndarray) -> np.ndarray:
	quantiles = np.quantile(reference, [0.2, 0.4, 0.6, 0.8])
	interior_edges = np.unique(quantiles)
	return np.concatenate(([-np.inf], interior_edges, [np.inf]))


def population_stability_index(
	reference: np.ndarray,
	observed: np.ndarray,
) -> float:
	"""Measure binned distribution shift with smoothed Population Stability Index."""
	if len(reference) == 0 or len(observed) == 0:
		raise ValueError("Reference and observed traffic batches must be non-empty.")
	if not np.isfinite(reference).all() or not np.isfinite(observed).all():
		raise ValueError("Drift inputs must contain only finite traffic counts.")
	if (reference < 0).any() or (observed < 0).any():
		raise ValueError("Drift inputs must contain non-negative traffic counts.")
	bin_edges = _psi_bin_edges(reference)
	expected = np.histogram(reference, bins=bin_edges)[0].astype(np.float64)
	actual = np.histogram(observed, bins=bin_edges)[0].astype(np.float64)
	epsilon = 1e-6
	expected_proportions = (expected + epsilon) / (expected.sum() + epsilon * len(expected))
	actual_proportions = (actual + epsilon) / (actual.sum() + epsilon * len(actual))
	return float(np.sum(
		(actual_proportions - expected_proportions)
		* np.log(actual_proportions / expected_proportions)
	))


def evaluate_drift(reference: np.ndarray, recent_batch: np.ndarray) -> dict[str, float | int | str]:
	psi = population_stability_index(reference, recent_batch)
	return {
		"status": "ALERT" if psi >= DRIFT_PSI_THRESHOLD else "PASS",
		"psi": psi,
		"threshold": DRIFT_PSI_THRESHOLD,
		"observations": len(recent_batch),
	}


def run_monitor_examples() -> list[dict[str, float | int | str]]:
	"""Print repeatable in-distribution and shifted batches against training data."""
	reference, cutoff, window_count = load_training_reference()
	rng = np.random.default_rng(DRIFT_RANDOM_STATE)
	normal_batch = rng.choice(reference, size=DRIFT_BATCH_SIZE, replace=True)
	shifted_batch = normal_batch + 2000.0
	examples = [
		("normal", normal_batch, "sampled with replacement from training-period traffic"),
		("shifted", shifted_batch, "normal batch shifted upward by 2,000 vehicles/hour"),
	]
	print("Traffic input drift monitor (binned Population Stability Index)")
	print(
		f"Training reference: {len(reference)} hourly values through {cutoff.isoformat()} "
		f"(Task 3 training portion of {window_count} continuous windows)."
	)
	print(
		f"Decision rule: PSI >= {DRIFT_PSI_THRESHOLD:.2f} is ALERT; PSI < "
		f"{DRIFT_PSI_THRESHOLD:.2f} is PASS."
	)
	results = []
	for name, batch, description in examples:
		result = evaluate_drift(reference, batch)
		result["batch"] = name
		result["simulation"] = description
		results.append(result)
		print(
			f"{name}: {result['status']} (PSI={result['psi']:.4f}, "
			f"threshold={result['threshold']:.2f}, n={result['observations']}; {description})"
		)
	return results


def main() -> None:
	parser = argparse.ArgumentParser(description="Serve traffic forecasts or run drift examples.")
	parser.add_argument(
		"--monitor-examples",
		action="store_true",
		help="Run deterministic normal and shifted drift examples, then exit.",
	)
	parser.add_argument("--host", default="0.0.0.0", help="API host (default: 0.0.0.0).")
	parser.add_argument("--port", type=int, default=8000, help="API port (default: 8000).")
	args = parser.parse_args()
	if args.monitor_examples:
		run_monitor_examples()
		return
	uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
	main()