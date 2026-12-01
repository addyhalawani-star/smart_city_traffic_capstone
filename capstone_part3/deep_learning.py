"""Task 3: next-hour traffic forecasting with an LSTM and TreeSHAP.

Run from any working directory with ``python deep_learning.py``. The script
reads Part 2's processed data and writes models, metrics, charts, and insights
under Part 3. Duplicate timestamps are averaged and windows never span a gap.
"""

from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_PATH = PROJECT_DIR / "capstone_part2" / "processed_traffic.csv"
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = BASE_DIR / "charts"
MODELS_DIR = BASE_DIR / "models"
LOG_PATH = BASE_DIR / "ml_pipeline.log"

LOGGER = logging.getLogger("deep_learning")
RANDOM_STATE = 42
SEQUENCE_LENGTH = 24
WINDOW_LENGTH = SEQUENCE_LENGTH + 1
HOUR_NS = pd.Timedelta(hours=1).value
HIDDEN_SIZE = 32
MAX_EPOCHS = 35
PATIENCE = 6
BATCH_SIZE = 256


def configure_logging() -> None:
	"""Use the Part 3 console and shared log-file convention."""
	LOGGER.setLevel(logging.INFO)
	LOGGER.handlers.clear()
	formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
	console = logging.StreamHandler(sys.stdout)
	console.setFormatter(formatter)
	file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
	file_handler.setFormatter(formatter)
	LOGGER.addHandler(console)
	LOGGER.addHandler(file_handler)
	LOGGER.propagate = False


def _normalise_name(value: Any) -> str:
	return "".join(character for character in str(value).lower() if character.isalnum())


def _find_column(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
	lookup = {_normalise_name(column): column for column in frame.columns}
	return next((lookup[_normalise_name(name)] for name in names if _normalise_name(name) in lookup), None)


def load_hourly_traffic(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
	"""Parse timestamps and average duplicate-time measurements into one series."""
	if not path.is_file():
		raise FileNotFoundError(f"Processed traffic dataset not found: {path}")
	raw = pd.read_csv(path)
	timestamp_column = _find_column(raw, ("date_time", "datetime", "timestamp", "date"))
	traffic_column = _find_column(raw, ("traffic_volume", "traffic volume", "traffic"))
	if timestamp_column is None or traffic_column is None:
		raise ValueError("Processed data must contain timestamp/date_time and traffic_volume columns.")

	work = pd.DataFrame({
		"timestamp": pd.to_datetime(raw[timestamp_column], errors="coerce", utc=True),
		"traffic_volume": pd.to_numeric(raw[traffic_column], errors="coerce"),
	}).dropna()
	if work.empty:
		raise ValueError("No rows have both a valid timestamp and traffic_volume.")
	work["traffic_volume"] = work["traffic_volume"].replace([np.inf, -np.inf], np.nan)
	work = work.dropna().sort_values("timestamp")
	hourly = work.groupby("timestamp", sort=True)["traffic_volume"].mean().to_frame()
	if len(hourly) <= SEQUENCE_LENGTH:
		raise ValueError("At least 25 unique hourly timestamps are required.")
	metadata = {
		"raw_rows": len(raw),
		"valid_rows": len(work),
		"unique_timestamps": len(hourly),
		"duplicate_rows_consolidated": len(work) - len(hourly),
		"duplicate_timestamp_groups": int(work["timestamp"].duplicated(keep=False).groupby(work["timestamp"]).any().sum()),
		"start_timestamp": hourly.index.min(),
		"end_timestamp": hourly.index.max(),
	}
	return hourly, metadata


def build_contiguous_windows(
	hourly: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, int]:
	"""Create 24-lag/next-hour windows within uninterrupted hourly segments."""
	timestamps = pd.DatetimeIndex(hourly.index)
	values = hourly["traffic_volume"].to_numpy(dtype=np.float64)
	timestamp_ns = timestamps.as_unit("ns").asi8
	segment_breaks = np.flatnonzero(np.diff(timestamp_ns) != HOUR_NS) + 1
	boundaries = np.concatenate(([0], segment_breaks, [len(hourly)]))
	input_windows: list[np.ndarray] = []
	targets: list[np.ndarray] = []
	target_positions: list[np.ndarray] = []
	for start, stop in zip(boundaries[:-1], boundaries[1:]):
		segment = values[start:stop]
		if len(segment) < WINDOW_LENGTH:
			continue
		windows = sliding_window_view(segment, WINDOW_LENGTH)
		input_windows.append(windows[:, :-1].copy())
		targets.append(windows[:, -1].copy())
		target_positions.append(np.arange(start + SEQUENCE_LENGTH, stop))
	if not input_windows:
		raise ValueError("No uninterrupted 25-hour windows are available.")

	features = np.concatenate(input_windows)
	labels = np.concatenate(targets)
	positions = np.concatenate(target_positions)
	target_timestamps = timestamps.take(positions)
	if not target_timestamps.is_monotonic_increasing:
		raise AssertionError("Generated target timestamps are not chronological.")
	candidate_windows = max(len(hourly) - SEQUENCE_LENGTH, 0)
	skipped_windows = candidate_windows - len(labels)
	return features, labels, target_timestamps, skipped_windows


class TrafficLSTM(nn.Module):
	"""Small univariate CPU LSTM for one-step-ahead traffic forecasts."""

	def __init__(self, hidden_size: int = HIDDEN_SIZE) -> None:
		super().__init__()
		self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
		self.output = nn.Linear(hidden_size, 1)

	def forward(self, sequence: torch.Tensor) -> torch.Tensor:
		_, (hidden, _) = self.lstm(sequence)
		return self.output(hidden[-1])


def train_lstm(
	x_train: np.ndarray,
	y_train: np.ndarray,
	x_validation: np.ndarray,
	y_validation: np.ndarray,
) -> tuple[TrafficLSTM, int, float]:
	"""Fit an LSTM with early stopping against chronological validation loss."""
	torch.manual_seed(RANDOM_STATE)
	torch.set_num_threads(1)
	model = TrafficLSTM().cpu()
	optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
	loss_function = nn.MSELoss()
	train_dataset = TensorDataset(
		torch.from_numpy(x_train), torch.from_numpy(y_train.reshape(-1, 1))
	)
	loader = DataLoader(
		train_dataset,
		batch_size=BATCH_SIZE,
		shuffle=True,
		num_workers=0,
		generator=torch.Generator().manual_seed(RANDOM_STATE),
	)
	validation_x = torch.from_numpy(x_validation)
	validation_y = torch.from_numpy(y_validation.reshape(-1, 1))
	best_loss = float("inf")
	best_state: dict[str, torch.Tensor] | None = None
	best_epoch = 0
	stale_epochs = 0

	for epoch in range(1, MAX_EPOCHS + 1):
		model.train()
		for batch_x, batch_y in loader:
			optimizer.zero_grad(set_to_none=True)
			loss = loss_function(model(batch_x), batch_y)
			loss.backward()
			optimizer.step()

		model.eval()
		with torch.no_grad():
			validation_loss = float(loss_function(model(validation_x), validation_y).item())
		if validation_loss < best_loss - 1e-6:
			best_loss = validation_loss
			best_epoch = epoch
			best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
			stale_epochs = 0
		else:
			stale_epochs += 1
		if stale_epochs >= PATIENCE:
			break

	if best_state is None:
		raise RuntimeError("LSTM training did not produce a valid validation checkpoint.")
	model.load_state_dict(best_state)
	LOGGER.info(
		"LSTM early stopping selected epoch %d (validation scaled MSE %.6f)",
		best_epoch, best_loss,
	)
	return model, best_epoch, best_loss


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
	return (
		float(mean_absolute_error(actual, predicted)),
		float(np.sqrt(mean_squared_error(actual, predicted))),
	)


def save_forecast_chart(
	timestamps: pd.DatetimeIndex,
	actual: np.ndarray,
	predictions: dict[str, np.ndarray],
	path: Path,
) -> None:
	fig, axis = plt.subplots(figsize=(8, 7))
	colors = {"LSTM": "#d95f02", "Persistence baseline": "#1b9e77", "Random forest": "#7570b3"}
	for name, predicted in predictions.items():
		axis.scatter(actual, predicted, s=9, alpha=0.2, label=name, color=colors[name], edgecolors="none")
	low = float(min(actual.min(), *(values.min() for values in predictions.values())))
	high = float(max(actual.max(), *(values.max() for values in predictions.values())))
	axis.plot([low, high], [low, high], color="#333333", linestyle="--", linewidth=1, label="Perfect forecast")
	axis.set(
		title=f"Next-hour traffic forecasts on {len(timestamps):,} held-out hours",
		xlabel="Actual traffic volume",
		ylabel="Predicted traffic volume",
	)
	axis.legend(frameon=False)
	fig.tight_layout()
	fig.savefig(path, dpi=160)
	plt.close(fig)


def save_tree_shap_chart(
	model: RandomForestRegressor,
	x_test: np.ndarray,
	feature_names: list[str],
	path: Path,
) -> tuple[list[tuple[str, float]], int]:
	"""Explain a reproducible held-out sample using TreeSHAP for the forest only."""
	sample_size = min(256, len(x_test))
	sample_indices = np.linspace(0, len(x_test) - 1, sample_size, dtype=int)
	sample = x_test[sample_indices]
	explainer = shap.TreeExplainer(model)
	shap_values = explainer.shap_values(sample)
	values = np.asarray(shap_values)
	if values.ndim == 3:
		values = values[:, :, 0]
	importance = np.abs(values).mean(axis=0)
	ordering = np.argsort(importance)[::-1]
	top_features = [(feature_names[index], float(importance[index])) for index in ordering[:5]]

	shap.summary_plot(
		values,
		sample,
		feature_names=feature_names,
		max_display=SEQUENCE_LENGTH,
		show=False,
	)
	fig = plt.gcf()
	fig.set_size_inches(10, 7)
	plt.title("TreeSHAP summary: random forest traffic forecaster")
	plt.tight_layout()
	fig.savefig(path, dpi=160, bbox_inches="tight")
	plt.close(fig)
	return top_features, sample_size


def write_insights(
	path: Path,
	metadata: dict[str, Any],
	window_count: int,
	skipped_windows: int,
	split_sizes: tuple[int, int, int],
	scaler_cutoff: pd.Timestamp,
	best_epoch: int,
	best_validation_loss: float,
	metrics: pd.DataFrame,
	shap_findings: list[tuple[str, float]],
	shap_sample_size: int,
) -> None:
	"""Write measured forecasting results, explainability scope, and caveats."""
	metric_lookup = metrics.set_index("model")
	lstm = metric_lookup.loc["LSTM"]
	baseline = metric_lookup.loc["Persistence baseline"]
	lstm_wins = lstm["mae"] < baseline["mae"] and lstm["rmse"] < baseline["rmse"]
	if lstm_wins:
		comparison = "The LSTM beat the persistence baseline on both MAE and RMSE."
	elif lstm["mae"] < baseline["mae"] or lstm["rmse"] < baseline["rmse"]:
		comparison = "The LSTM improved one metric but did not beat the baseline on both MAE and RMSE."
	else:
		comparison = "The LSTM did not beat the persistence baseline on MAE or RMSE."

	lines = [
		"# Task 3: Deep Learning with Explainability",
		"",
		"## Forecasting setup",
		"The target is traffic volume at the next hourly timestamp, predicted from the preceding 24 hourly observations. "
		"Rows sharing a timestamp were consolidated with the mean traffic volume so repeated measurements are not summed. "
		"Windows crossing any missing-hour gap were excluded.",
		"",
		f"The input contained {metadata['raw_rows']:,} rows and {metadata['valid_rows']:,} rows with valid timestamps and traffic. "
		f"Consolidation produced {metadata['unique_timestamps']:,} distinct timestamps, combining "
		f"{metadata['duplicate_rows_consolidated']:,} repeated rows. From {window_count + skipped_windows:,} possible "
		f"24-hour-history windows, {window_count:,} were continuous and {skipped_windows:,} were skipped because of gaps.",
		f"Targets were split chronologically into {split_sizes[0]:,} training, {split_sizes[1]:,} validation, and "
		f"{split_sizes[2]:,} test windows. The StandardScaler was fit only on hourly observations through "
		f"{scaler_cutoff.isoformat()} (the training cutoff). The one-layer, {HIDDEN_SIZE}-unit CPU LSTM used "
		f"validation-loss early stopping and selected epoch {best_epoch} (scaled validation MSE "
		f"{best_validation_loss:.6f}).",
		"",
		"## Held-out test results",
		"All models were scored on the same chronological test targets. The persistence baseline predicts that the "
		"next hour equals the last observed hour.",
		"",
		"| Model | MAE | RMSE |",
		"|---|---:|---:|",
	]
	for model_name in ("LSTM", "Persistence baseline", "Random forest"):
		row = metric_lookup.loc[model_name]
		lines.append(f"| {model_name} | {row['mae']:.3f} | {row['rmse']:.3f} |")
	lines += ["", comparison, "", "## TreeSHAP findings"]
	lines.append(
		f"TreeSHAP was applied to the random forest model only, using a reproducible sample of "
		f"{shap_sample_size:,} held-out test windows. It does not explain the LSTM. Mean absolute SHAP "
		"values rank the following hourly lags as the strongest contributors to the tree model's forecasts:"
	)
	for rank, (feature, value) in enumerate(shap_findings, start=1):
		lag = feature.removeprefix("lag_").removesuffix("h")
		lines.append(f"{rank}. {lag}-hour lag (mean absolute SHAP value {value:.3f}).")
	lines += [
		"",
		"![Actual versus predicted traffic](../charts/deep_learning_actual_vs_predicted.png)",
		"",
		"![TreeSHAP summary for the random forest model](../charts/deep_learning_tree_shap_summary.png)",
		"",
		"## Limitations and run instructions",
		"This is univariate historical forecasting: it uses traffic volume only, not weather, incidents, road locations, "
		"or live conditions. Missing-hour gaps reduce the available examples, and performance on this historical "
		"chronological holdout may not generalize to other periods or locations. SHAP attributions describe the fitted "
		"random forest and are not causal explanations. The persistence baseline is intentionally simple; the tree model "
		"is a non-neural comparator, not an additional deep-learning model.",
		"",
		"Tested in the workspace Python 3.14 environment with CPU execution. Install Task 3 dependencies with "
		"`python -m pip install -r capstone_part3/requirements_deep_learning.txt`, then run "
		"`python capstone_part3/deep_learning.py` from the repository root. No separate compatible interpreter is required.",
		"",
	]
	path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
	configure_logging()
	for directory in (RESULTS_DIR, CHARTS_DIR, MODELS_DIR):
		directory.mkdir(parents=True, exist_ok=True)

	try:
		LOGGER.info("Loading traffic data from %s", DATA_PATH)
		hourly, metadata = load_hourly_traffic(DATA_PATH)
		LOGGER.info(
			"Consolidated %d valid rows into %d timestamps (%d duplicate rows combined)",
			metadata["valid_rows"], metadata["unique_timestamps"], metadata["duplicate_rows_consolidated"],
		)
		x_raw, y_raw, target_timestamps, skipped_windows = build_contiguous_windows(hourly)
		window_count = len(y_raw)
		LOGGER.info(
			"Generated %d continuous windows; skipped %d candidate windows crossing missing hours",
			window_count, skipped_windows,
		)

		train_end = int(window_count * 0.70)
		validation_end = int(window_count * 0.85)
		if train_end < 1 or validation_end <= train_end or validation_end >= window_count:
			raise ValueError("Not enough windows for non-empty chronological train/validation/test splits.")
		train_indices = np.arange(0, train_end)
		validation_indices = np.arange(train_end, validation_end)
		test_indices = np.arange(validation_end, window_count)
		if not (
			target_timestamps[train_indices[-1]] < target_timestamps[validation_indices[0]]
			and target_timestamps[validation_indices[-1]] < target_timestamps[test_indices[0]]
		):
			raise AssertionError("Chronological split boundaries are not strictly ordered.")

		scaler_cutoff = target_timestamps[train_indices[-1]]
		training_traffic = hourly.loc[hourly.index <= scaler_cutoff, ["traffic_volume"]]
		scaler = StandardScaler().fit(training_traffic)
		x_scaled = scaler.transform(x_raw.reshape(-1, 1)).reshape(x_raw.shape).astype(np.float32)
		y_scaled = scaler.transform(y_raw.reshape(-1, 1)).ravel().astype(np.float32)
		x_lstm = x_scaled[:, :, np.newaxis]

		model, best_epoch, best_validation_loss = train_lstm(
			x_lstm[train_indices], y_scaled[train_indices],
			x_lstm[validation_indices], y_scaled[validation_indices],
		)
		model.eval()
		with torch.no_grad():
			lstm_scaled = model(torch.from_numpy(x_lstm[test_indices])).numpy().ravel()
		lstm_predictions = scaler.inverse_transform(lstm_scaled.reshape(-1, 1)).ravel()

		tree_feature_names = [f"lag_{lag}h" for lag in range(SEQUENCE_LENGTH, 0, -1)]
		tree_model = RandomForestRegressor(
			n_estimators=160,
			max_depth=14,
			min_samples_leaf=2,
			max_features=0.8,
			n_jobs=1,
			random_state=RANDOM_STATE,
		)
		tree_model.fit(x_raw[train_indices], y_raw[train_indices])
		tree_predictions = tree_model.predict(x_raw[test_indices])
		baseline_predictions = x_raw[test_indices, -1]
		actual = y_raw[test_indices]

		prediction_map = {
			"LSTM": lstm_predictions,
			"Persistence baseline": baseline_predictions,
			"Random forest": tree_predictions,
		}
		metric_rows = []
		for model_name, predictions in prediction_map.items():
			mae, rmse = _regression_metrics(actual, predictions)
			metric_rows.append({
				"model": model_name,
				"mae": mae,
				"rmse": rmse,
				"test_observations": len(actual),
			})
			LOGGER.info("%s test MAE=%.3f RMSE=%.3f", model_name, mae, rmse)
		metrics = pd.DataFrame(metric_rows)
		metrics.to_csv(RESULTS_DIR / "deep_learning_metrics.csv", index=False)

		joblib.dump(scaler, MODELS_DIR / "deep_learning_scaler.joblib")
		torch.save({
			"state_dict": model.state_dict(),
			"input_size": 1,
			"hidden_size": HIDDEN_SIZE,
			"sequence_length": SEQUENCE_LENGTH,
			"scaler_cutoff": scaler_cutoff.isoformat(),
		}, MODELS_DIR / "traffic_lstm.pt")
		joblib.dump(tree_model, MODELS_DIR / "traffic_random_forest.joblib")
		save_forecast_chart(
			target_timestamps[test_indices], actual, prediction_map,
			CHARTS_DIR / "deep_learning_actual_vs_predicted.png",
		)
		shap_findings, shap_sample_size = save_tree_shap_chart(
			tree_model,
			x_raw[test_indices],
			tree_feature_names,
			CHARTS_DIR / "deep_learning_tree_shap_summary.png",
		)
		write_insights(
			RESULTS_DIR / "deep_learning_insights.md",
			metadata,
			window_count,
			skipped_windows,
			(len(train_indices), len(validation_indices), len(test_indices)),
			scaler_cutoff,
			best_epoch,
			best_validation_loss,
			metrics,
			shap_findings,
			shap_sample_size,
		)
		LOGGER.info("Task 3 deep-learning workflow completed successfully")
	except Exception as exc:
		LOGGER.exception("Task 3 deep-learning workflow failed: %s", exc)
		raise


if __name__ == "__main__":
	main()