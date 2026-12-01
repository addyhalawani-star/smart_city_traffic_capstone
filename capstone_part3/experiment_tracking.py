"""Import the completed Task 3 forecast evaluation into local MLflow.

This script never trains or evaluates models. It reads the saved Task 3 metrics,
records one idempotent MLflow run per model, and links model files by repository
path instead of uploading or duplicating them.
"""

from __future__ import annotations

import logging
import math
import subprocess
import sys
from io import StringIO
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
RESULTS_DIR = BASE_DIR / "results"
TRACKING_DB = BASE_DIR / "mlflow.db"
METRICS_PATH = RESULTS_DIR / "deep_learning_metrics.csv"
COMPARISON_PATH = RESULTS_DIR / "mlflow_model_comparison.csv"
REPORT_PATH = RESULTS_DIR / "task4_experiment_tracking.md"
EXPERIMENT_NAME = "I-94 Next-Hour Traffic Forecasting"
SOURCE_COMMIT = "fa548e38f7f7d0f63c792c61930fb1f856eaa1d1"
METRICS_ORIGIN = f"imported_from_completed_task3_evaluation:{SOURCE_COMMIT}"
LOGGER = logging.getLogger("experiment_tracking")

SPLIT_PARAMS = {
	"sequence_length_hours": 24,
	"split_chronology": "70/15/15",
	"train_windows": 20209,
	"validation_windows": 4331,
	"test_windows": 4331,
	"target": "next_hour_traffic_volume",
	"input_feature": "traffic_volume_only",
}

MODEL_SPECS: tuple[dict[str, Any], ...] = (
	{
		"model_name": "Persistence baseline",
		"params": {
			**SPLIT_PARAMS,
			"model_type": "persistence_baseline",
			"prediction_rule": "predict_last_observed_hour",
		},
		"repository_model_path": (
			"capstone_part3/deep_learning.py (baseline_predictions uses the final 24-hour lag)"
		),
		"repository_scaler_path": "not applicable",
	},
	{
		"model_name": "LSTM",
		"params": {
			**SPLIT_PARAMS,
			"model_type": "one_layer_univariate_lstm",
			"input_size": 1,
			"hidden_size": 32,
			"optimizer": "Adam",
			"learning_rate": 0.001,
			"loss": "mean_squared_error",
			"batch_size": 256,
			"maximum_epochs": 35,
			"early_stopping_patience": 6,
			"selected_epoch": 33,
			"validation_scaled_mse": 0.024345,
			"random_state": 42,
			"scaler": "StandardScaler fit on training-era hourly traffic only",
		},
		"repository_model_path": "capstone_part3/models/traffic_lstm.pt",
		"repository_scaler_path": "capstone_part3/models/deep_learning_scaler.joblib",
	},
	{
		"model_name": "Random forest",
		"params": {
			**SPLIT_PARAMS,
			"model_type": "RandomForestRegressor",
			"n_estimators": 160,
			"max_depth": 14,
			"min_samples_leaf": 2,
			"max_features": 0.8,
			"n_jobs": 1,
			"random_state": 42,
		},
		"repository_model_path": "capstone_part3/models/traffic_random_forest.joblib",
		"repository_scaler_path": "not applicable",
	},
)


def configure_logging() -> None:
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s %(levelname)s %(name)s: %(message)s",
		stream=sys.stdout,
		force=True,
	)


def tracking_uri() -> str:
	"""Use a workspace-local SQLite database for durable tracking metadata."""
	return f"sqlite:///{TRACKING_DB.as_posix()}"


def load_committed_metrics() -> pd.DataFrame:
	"""Load the metrics exactly as saved in the pinned Task 3 source commit."""
	completed_commit = subprocess.run(
		["git", "cat-file", "-e", f"{SOURCE_COMMIT}^{{commit}}"],
		cwd=PROJECT_DIR,
		capture_output=True,
		text=True,
		check=False,
	)
	if completed_commit.returncode:
		raise RuntimeError(f"Task 3 source commit is unavailable: {SOURCE_COMMIT}")
	committed_csv = subprocess.run(
		["git", "show", f"{SOURCE_COMMIT}:capstone_part3/results/deep_learning_metrics.csv"],
		cwd=PROJECT_DIR,
		capture_output=True,
		text=True,
		check=True,
	).stdout
	metrics = pd.read_csv(StringIO(committed_csv))
	if not METRICS_PATH.is_file():
		raise FileNotFoundError(f"Task 3 metrics CSV not found: {METRICS_PATH}")
	working_metrics = pd.read_csv(METRICS_PATH)
	if not metrics.equals(working_metrics):
		raise ValueError("Working Task 3 metrics do not match the CSV in the pinned source commit.")
	required = {"model", "mae", "rmse", "test_observations"}
	if not required.issubset(metrics.columns):
		raise ValueError(f"Task 3 metrics are missing columns: {sorted(required - set(metrics.columns))}")
	expected_models = {spec["model_name"] for spec in MODEL_SPECS}
	if set(metrics["model"]) != expected_models or len(metrics) != len(expected_models):
		raise ValueError("Task 3 metrics do not contain exactly the expected three models.")
	if set(metrics["test_observations"].astype(int)) != {SPLIT_PARAMS["test_windows"]}:
		raise ValueError("Test observation count does not match the committed chronological split.")
	return metrics


def _experiment(client: MlflowClient) -> Any:
	experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
	if experiment is None:
		experiment_id = client.create_experiment(EXPERIMENT_NAME)
		experiment = client.get_experiment(experiment_id)
	if experiment is None:
		raise RuntimeError(f"Could not load MLflow experiment {EXPERIMENT_NAME!r}.")
	return experiment


def _existing_run(
	client: MlflowClient,
	experiment_id: str,
	unique_key: str,
) -> Any | None:
	runs = client.search_runs(
		[experiment_id],
		filter_string=f"tags.task4_source_key = '{unique_key}'",
		max_results=10,
	)
	if len(runs) > 1:
		raise RuntimeError(f"Found duplicate MLflow runs for idempotency key {unique_key!r}.")
	return runs[0] if runs else None


def _verify_existing_run(
	run: Any,
	params: dict[str, Any],
	mae: float,
	rmse: float,
	model_name: str,
) -> None:
	for key, value in params.items():
		if run.data.params.get(key) != str(value):
			raise ValueError(f"Existing run {run.info.run_id} has a different parameter {key!r}.")
	for key, expected in (("test_mae", mae), ("test_rmse", rmse)):
		observed = run.data.metrics.get(key)
		if observed is None or not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-10):
			raise ValueError(f"Existing {model_name} run has mismatched metric {key!r}.")
	if run.data.tags.get("source_commit") != SOURCE_COMMIT:
		raise ValueError(f"Existing {model_name} run has an unexpected source commit.")


def record_run(
	client: MlflowClient,
	experiment_id: str,
	spec: dict[str, Any],
	metrics: pd.Series,
) -> str:
	model_name = str(spec["model_name"])
	params = spec["params"]
	mae = float(metrics["mae"])
	rmse = float(metrics["rmse"])
	unique_key = f"{SOURCE_COMMIT}:{model_name}"
	existing = _existing_run(client, experiment_id, unique_key)
	if existing is not None:
		_verify_existing_run(existing, params, mae, rmse, model_name)
		LOGGER.info("Reusing existing %s run %s", model_name, existing.info.run_id)
		return existing.info.run_id

	with mlflow.start_run(experiment_id=experiment_id, run_name=model_name) as active_run:
		mlflow.set_tags({
			"model_name": model_name,
			"source_commit": SOURCE_COMMIT,
			"metrics_origin": METRICS_ORIGIN,
			"task4_source_key": unique_key,
			"repository_model_path": spec["repository_model_path"],
			"repository_scaler_path": spec["repository_scaler_path"],
			"artifact_policy": "repository_path_reference_only_no_model_upload",
		})
		mlflow.log_params(params)
		mlflow.log_metrics({"test_mae": mae, "test_rmse": rmse})
		run_id = active_run.info.run_id
	LOGGER.info("Created %s run %s", model_name, run_id)
	return run_id


def query_and_export(
	client: MlflowClient,
	experiment_id: str,
	metrics: pd.DataFrame,
) -> pd.DataFrame:
	runs = client.search_runs(
		[experiment_id],
		filter_string=f"tags.source_commit = '{SOURCE_COMMIT}'",
		order_by=["attributes.start_time ASC"],
		max_results=100,
	)
	by_name: dict[str, Any] = {}
	for run in runs:
		model_name = run.data.tags.get("model_name")
		if model_name in by_name:
			raise RuntimeError(f"More than one Task 4 run exists for {model_name!r}.")
		by_name[model_name] = run
	expected_names = [str(spec["model_name"]) for spec in MODEL_SPECS]
	if set(by_name) != set(expected_names):
		raise RuntimeError(f"Expected three Task 4 runs; found {sorted(by_name)}.")

	metric_rows = metrics.set_index("model")
	rows = []
	for model_name in expected_names:
		run = by_name[model_name]
		row = metric_rows.loc[model_name]
		mae = float(row["mae"])
		rmse = float(row["rmse"])
		for metric_name, expected in (("test_mae", mae), ("test_rmse", rmse)):
			observed = run.data.metrics.get(metric_name)
			if observed is None or not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-10):
				raise AssertionError(f"MLflow {metric_name} does not match Task 3 for {model_name}.")
		if run.data.tags.get("metrics_origin") != METRICS_ORIGIN:
			raise AssertionError(f"MLflow metrics provenance is incorrect for {model_name}.")
		rows.append({
			"model_name": model_name,
			"run_id": run.info.run_id,
			"source_commit": SOURCE_COMMIT,
			"mae": mae,
			"rmse": rmse,
		})
	comparison = pd.DataFrame(rows)
	RESULTS_DIR.mkdir(parents=True, exist_ok=True)
	comparison.to_csv(COMPARISON_PATH, index=False)
	return comparison


def write_report(comparison: pd.DataFrame) -> None:
	"""Write a short report based on the verified MLflow query results."""
	rows = comparison.set_index("model_name")
	forest = rows.loc["Random forest"]
	lstm = rows.loc["LSTM"]
	baseline = rows.loc["Persistence baseline"]
	lines = [
		"# Task 4: MLflow Experiment Tracking",
		"",
		"## Why MLflow",
		"MLflow provides a searchable local experiment history for model parameters, evaluation metrics, and provenance. "
		"A local SQLite backend keeps this comparison usable without a hosted tracking service.",
		"",
		"## Implementation",
		f"The experiment **{EXPERIMENT_NAME}** contains one run each for the persistence baseline, LSTM, and random forest. "
		f"The runs import metrics from the completed Task 3 evaluation at `{SOURCE_COMMIT}`; no models were retrained. "
		"Each run records its model settings, test MAE/RMSE, source commit, and imported-metrics provenance. Model and scaler "
		"artifacts are referenced by repository path in tags rather than copied into the MLflow artifact store. Tracking data "
		f"is stored locally in `{TRACKING_DB.relative_to(PROJECT_DIR).as_posix()}`.",
		"",
		"## Comparison",
		"| Model | Test MAE | Test RMSE | Run ID |",
		"|---|---:|---:|---|",
	]
	for _, row in comparison.iterrows():
		lines.append(
			f"| {row['model_name']} | {row['mae']:.3f} | {row['rmse']:.3f} | `{row['run_id']}` |"
		)
	lines += [
		"",
		f"Random forest had the lowest errors: its MAE was {float(lstm['mae'] - forest['mae']):.3f} lower and its RMSE "
		f"{float(lstm['rmse'] - forest['rmse']):.3f} lower than the LSTM. The LSTM substantially outperformed the "
		f"persistence baseline (MAE {float(baseline['mae'] - lstm['mae']):.3f} lower; RMSE "
		f"{float(baseline['rmse'] - lstm['rmse']):.3f} lower). This comparison reflects the saved Task 3 test split only.",
		"",
		"## Reproduce and open in Codespaces",
		"From the repository root, install the tracking dependency and import the committed Task 3 results:",
		"",
		"```bash",
		"python -m pip install -r capstone_part3/requirements_tracking.txt",
		"python capstone_part3/experiment_tracking.py",
		"```",
		"",
		"Start the local UI, then open the forwarded port 5000 from the Codespaces Ports panel:",
		"",
		"```bash",
		"mlflow ui --backend-store-uri sqlite:///capstone_part3/mlflow.db --host 0.0.0.0 --port 5000",
		"```",
		"",
		"Alternatively, from a Codespaces terminal with `CODESPACE_NAME` set, open the forwarded URL:",
		"",
		"```bash",
		"\"$BROWSER\" \"https://${CODESPACE_NAME}-5000.app.github.dev\"",
		"```",
		"",
		"## Limitations",
		"This is a tracking/import exercise, not a new evaluation: all scores come from one historical chronological holdout "
		"and have not been independently recomputed. The baseline, neural model, and tree model have different complexity; "
		"this table compares predictive errors but does not estimate statistical significance. Repository-path tags do not "
		"package the model files, so the referenced paths must exist in the same repository checkout. The local SQLite store "
		"is not a shared or backed-up tracking server.",
		"",
	]
	REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
	configure_logging()
	RESULTS_DIR.mkdir(parents=True, exist_ok=True)
	mlflow.set_tracking_uri(tracking_uri())
	client = MlflowClient(tracking_uri=tracking_uri())
	metrics = load_committed_metrics()
	experiment = _experiment(client)
	mlflow.set_experiment(EXPERIMENT_NAME)
	LOGGER.info("Using experiment %s (ID %s)", EXPERIMENT_NAME, experiment.experiment_id)
	metric_rows = metrics.set_index("model")
	for spec in MODEL_SPECS:
		record_run(client, experiment.experiment_id, spec, metric_rows.loc[spec["model_name"]])
	comparison = query_and_export(client, experiment.experiment_id, metrics)
	write_report(comparison)
	LOGGER.info("Verified and exported exactly %d runs to %s", len(comparison), COMPARISON_PATH)


if __name__ == "__main__":
	main()