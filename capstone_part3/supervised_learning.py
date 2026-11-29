"""Task 1 supervised-learning workflow for the traffic capstone.

The high_risk target is a weather/congestion proxy, not observed accident data.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
	ConfusionMatrixDisplay,
	accuracy_score,
	f1_score,
	mean_absolute_error,
	precision_score,
	r2_score,
	recall_score,
	roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42

# Severe conditions selected for the proxy label. Low-visibility conditions are
# separately listed; either set can combine with High/Severe congestion.
SEVERE_WEATHER_TERMS = (
	"thunderstorm", "tornado", "hurricane", "blizzard", "heavy snow",
	"heavy rain", "freezing rain", "ice storm",
)
LOW_VISIBILITY_TERMS = ("fog", "mist", "haze", "smoke", "dust", "sand", "low visibility")


def configure_logging(output_dir: Path) -> None:
	"""Log to both the terminal and the Part 3 log file."""
	output_dir.mkdir(parents=True, exist_ok=True)
	LOGGER.setLevel(logging.INFO)
	LOGGER.handlers.clear()
	formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
	console = logging.StreamHandler(sys.stdout)
	console.setFormatter(formatter)
	file_handler = logging.FileHandler(output_dir / "ml_pipeline.log", encoding="utf-8")
	file_handler.setFormatter(formatter)
	LOGGER.addHandler(console)
	LOGGER.addHandler(file_handler)
	LOGGER.propagate = False


def find_timestamp_column(frame: pd.DataFrame) -> tuple[str, pd.Series]:
	"""Find and parse a likely timestamp column, failing clearly if absent."""
	preferred = ("timestamp", "datetime", "date_time", "date")
	candidates = sorted(
		frame.columns,
		key=lambda col: (str(col).lower() not in preferred, str(col).lower()),
	)
	for column in candidates:
		name = str(column).lower()
		if not any(token in name for token in ("time", "date")):
			continue
		parsed = pd.to_datetime(frame[column], errors="coerce", utc=True)
		if parsed.notna().mean() >= 0.8:
			return column, parsed
	raise ValueError("Could not identify a usable timestamp/date column (80% parse requirement).")


def _truthy_flag(values: pd.Series) -> pd.Series:
	"""Convert common boolean, numeric, and text holiday encodings to flags."""
	if pd.api.types.is_bool_dtype(values):
		return values.fillna(False)
	if pd.api.types.is_numeric_dtype(values):
		return values.fillna(0).ne(0)
	text = values.fillna("").astype(str).str.strip().str.lower()
	return text.isin({"1", "true", "yes", "y", "holiday"})


def prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, str, list[str]]:
	"""Add reproducible calendar features while retaining safe engineered inputs."""
	timestamp_column, timestamps = find_timestamp_column(frame)
	work = frame.copy()
	work["_parsed_timestamp"] = timestamps
	work = work.loc[work["_parsed_timestamp"].notna()].sort_values("_parsed_timestamp").reset_index(drop=True)
	timestamps = work["_parsed_timestamp"]

	work["hour"] = timestamps.dt.hour
	work["day_of_week"] = timestamps.dt.dayofweek
	work["month"] = timestamps.dt.month
	work["day_of_month"] = timestamps.dt.day
	work["hour_sin"] = np.sin(2 * np.pi * work["hour"] / 24)
	work["hour_cos"] = np.cos(2 * np.pi * work["hour"] / 24)
	work["day_of_week_sin"] = np.sin(2 * np.pi * work["day_of_week"] / 7)
	work["day_of_week_cos"] = np.cos(2 * np.pi * work["day_of_week"] / 7)
	work["weekend_flag"] = timestamps.dt.dayofweek.isin([5, 6]).astype(int)

	holiday_columns = [c for c in work.columns if "holiday" in str(c).lower() and c != "holiday_flag"]
	if holiday_columns:
		work["holiday_flag"] = pd.concat(
			[_truthy_flag(work[c]) for c in holiday_columns], axis=1
		).any(axis=1).astype(int)
	elif "holiday_flag" not in work.columns:
		LOGGER.warning("No holiday field found; holiday_flag is set to 0.")
		work["holiday_flag"] = 0
	else:
		work["holiday_flag"] = _truthy_flag(work["holiday_flag"]).astype(int)

	# Preserve the input weather fields (including existing encodings). The
	# text condition is also used below to create the documented proxy target.
	weather_text_columns = [
		c for c in work.columns
		if "weather" in str(c).lower()
		and (pd.api.types.is_object_dtype(work[c]) or pd.api.types.is_string_dtype(work[c]))
	]
	if weather_text_columns:
		weather_text = work[weather_text_columns].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
	else:
		weather_text = pd.Series("", index=work.index, dtype="object")
		LOGGER.warning("No textual weather condition found; proxy risk label may contain only zeros.")

	work = work.drop(columns=[timestamp_column, "_parsed_timestamp"], errors="ignore")
	return work, timestamps.reset_index(drop=True), weather_text.reset_index(drop=True), weather_text_columns


def chronological_split(timestamps: pd.Series, train_fraction: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
	"""Split chronologically at a timestamp boundary so duplicate times stay together."""
	unique_times = pd.Index(timestamps.dropna().unique()).sort_values()
	if len(unique_times) < 2:
		raise ValueError("At least two distinct timestamps are required for a chronological split.")
	counts = timestamps.value_counts()
	cumulative = np.cumsum([counts.loc[value] for value in unique_times])
	boundary = int(np.argmin(np.abs(cumulative - len(timestamps) * train_fraction)))
	boundary = min(boundary, len(unique_times) - 2)
	cutoff = unique_times[boundary]
	train_mask = timestamps.to_numpy() <= cutoff
	train_indices = np.flatnonzero(train_mask)
	test_indices = np.flatnonzero(~train_mask)
	if not len(train_indices) or not len(test_indices):
		raise ValueError("Chronological split produced an empty partition.")
	return train_indices, test_indices


def make_preprocessor(x_train: pd.DataFrame) -> ColumnTransformer:
	"""Build preprocessing that learns imputation, scaling, and categories on train only."""
	numeric_columns = x_train.select_dtypes(include=[np.number, "bool"]).columns.tolist()
	categorical_columns = [c for c in x_train.columns if c not in numeric_columns]
	try:
		encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
	except TypeError:  # scikit-learn < 1.2
		encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

	transformers: list[tuple[str, Any, list[str]]] = []
	if numeric_columns:
		transformers.append(("numeric", Pipeline([
			("imputer", SimpleImputer(strategy="median")),
			("scaler", StandardScaler()),
		]), numeric_columns))
	if categorical_columns:
		transformers.append(("categorical", Pipeline([
			("imputer", SimpleImputer(strategy="most_frequent")),
			("encoder", encoder),
		]), categorical_columns))
	if not transformers:
		raise ValueError("No usable feature columns remain after excluding target-derived fields.")
	return ColumnTransformer(transformers, remainder="drop")


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
	"""Return transformed feature names for Random Forest importance exports."""
	try:
		return [str(name) for name in preprocessor.get_feature_names_out()]
	except (AttributeError, ValueError):
		return [f"transformed_feature_{i}" for i in range(len(preprocessor.transformers_))]


def save_regression_chart(y_true: pd.Series, y_pred: np.ndarray, model_name: str, charts_dir: Path) -> None:
	fig, axis = plt.subplots(figsize=(7, 6))
	axis.scatter(y_true, y_pred, alpha=0.55, edgecolors="none")
	low = float(min(y_true.min(), np.min(y_pred)))
	high = float(max(y_true.max(), np.max(y_pred)))
	axis.plot([low, high], [low, high], "r--", linewidth=1)
	axis.set(title=f"{model_name}: actual vs predicted traffic volume", xlabel="Actual", ylabel="Predicted")
	fig.tight_layout()
	fig.savefig(charts_dir / f"{model_name}_actual_vs_predicted.png", dpi=150)
	plt.close(fig)


def record_classifier_metrics(
	model_name: str, y_true: pd.Series, y_pred: np.ndarray, probabilities: np.ndarray,
	classes: np.ndarray, metrics: list[dict[str, Any]], charts_dir: Path,
) -> None:
	"""Record standard scores and a confusion matrix; ROC AUC uses probabilities."""
	average = "binary" if len(classes) == 2 else "macro"
	metrics.extend([
		{"model": model_name, "task": "classification", "metric": "accuracy", "value": accuracy_score(y_true, y_pred)},
		{"model": model_name, "task": "classification", "metric": "precision", "value": precision_score(y_true, y_pred, average=average, zero_division=0)},
		{"model": model_name, "task": "classification", "metric": "recall", "value": recall_score(y_true, y_pred, average=average, zero_division=0)},
		{"model": model_name, "task": "classification", "metric": "f1", "value": f1_score(y_true, y_pred, average=average, zero_division=0)},
	])
	try:
		if len(classes) == 2:
			auc = roc_auc_score(y_true, probabilities[:, 1])
		else:
			auc = roc_auc_score(y_true, probabilities, multi_class="ovr", average="weighted", labels=classes)
		metrics.append({"model": model_name, "task": "classification", "metric": "roc_auc", "value": auc})
	except ValueError as exc:
		LOGGER.warning("ROC AUC unavailable for %s: %s", model_name, exc)
		metrics.append({"model": model_name, "task": "classification", "metric": "roc_auc", "value": np.nan})

	fig, axis = plt.subplots(figsize=(7, 6))
	ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=classes, ax=axis, colorbar=False)
	axis.set_title(f"{model_name} confusion matrix")
	fig.tight_layout()
	fig.savefig(charts_dir / f"{model_name}_confusion_matrix.png", dpi=150)
	plt.close(fig)


def main() -> None:
	script_dir = Path(__file__).resolve().parent
	project_dir = script_dir.parent
	data_path = project_dir / "capstone_part2" / "processed_traffic.csv"
	results_dir = script_dir / "results"
	models_dir = script_dir / "models"
	charts_dir = script_dir / "charts"
	for directory in (results_dir, models_dir, charts_dir):
		directory.mkdir(parents=True, exist_ok=True)
	configure_logging(script_dir)

	try:
		LOGGER.info("Loading processed traffic data from %s", data_path)
		if not data_path.exists():
			raise FileNotFoundError(f"Input dataset not found: {data_path}")
		raw = pd.read_csv(data_path)
		if "traffic_volume" not in raw.columns:
			raise KeyError("Required regression target 'traffic_volume' is missing.")

		features, timestamps, weather_text, weather_columns = prepare_features(raw)
		traffic = pd.to_numeric(features["traffic_volume"], errors="coerce")
		valid = traffic.notna()
		features = features.loc[valid].reset_index(drop=True)
		timestamps = timestamps.loc[valid].reset_index(drop=True)
		weather_text = weather_text.loc[valid].reset_index(drop=True)
		traffic = traffic.loc[valid].reset_index(drop=True)
		train_idx, test_idx = chronological_split(timestamps)

		q25, q50, q75 = [float(value) for value in traffic.iloc[train_idx].quantile([0.25, 0.5, 0.75])]
		congestion = pd.Series(
			np.select(
				[traffic <= q25, traffic <= q50, traffic <= q75],
				["Low", "Medium", "High"],
				default="Severe",
			),
			index=traffic.index,
			name="congestion_category",
		)
		severe_weather = weather_text.apply(lambda text: any(term in text for term in SEVERE_WEATHER_TERMS))
		low_visibility = weather_text.apply(lambda text: any(term in text for term in LOW_VISIBILITY_TERMS))
		high_risk = ((congestion.isin(["High", "Severe"])) & (severe_weather | low_visibility)).astype(int)

		# Exclude direct targets and any target-derived labels/scores to prevent leakage.
		forbidden = {"traffic_volume", "congestion_category", "high_risk"}
		safe_columns = [
			c for c in features.columns
			if c not in forbidden
			and not any(token in str(c).lower() for token in ("congestion", "accident", "crash", "high_risk", "risk_label"))
			and not pd.api.types.is_datetime64_any_dtype(features[c])
		]
		x = features[safe_columns].replace([np.inf, -np.inf], np.nan)
		x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
		targets = {
			"linear_regression": traffic,
			"random_forest_regressor": traffic,
			"logistic_regression": congestion,
			"random_forest_classifier": high_risk,
		}

		definitions = {
			"input_file": str(data_path),
			"split": "chronological 80/20 by distinct timestamp; identical timestamps remain together",
			"input_features": safe_columns,
			"generated_time_features": ["hour", "day_of_week", "month", "day_of_month", "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos", "weekend_flag", "holiday_flag"],
			"weather_text_columns_used_for_proxy": [str(c) for c in weather_columns],
			"regression_target": "traffic_volume",
			"congestion_thresholds_from_training_only": {"q25": q25, "q50": q50, "q75": q75},
			"congestion_categories": "Low <= q25; Medium <= q50; High <= q75; Severe > q75",
			"high_risk_proxy_definition": "1 when High/Severe congestion coincides with selected severe or low-visibility weather; otherwise 0. This is a proxy label, not actual accident data.",
			"selected_severe_weather_categories": list(SEVERE_WEATHER_TERMS),
			"selected_low_visibility_weather_categories": list(LOW_VISIBILITY_TERMS),
			"class_imbalance": "class_weight='balanced' for both classifiers",
		}
		with (results_dir / "feature_definitions_and_thresholds.json").open("w", encoding="utf-8") as file:
			json.dump(definitions, file, indent=2)

		model_specs = [
			("linear_regression", LinearRegression(), "regression", traffic),
			("random_forest_regressor", RandomForestRegressor(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1), "regression", traffic),
			("logistic_regression", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE), "classification", congestion),
			("random_forest_classifier", RandomForestClassifier(n_estimators=100, max_depth=15, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1), "classification", high_risk),
		]
		metric_rows: list[dict[str, Any]] = []
		for model_name, estimator, task, target in model_specs:
			y_train, y_test = target.iloc[train_idx], target.iloc[test_idx]
			if task == "classification" and y_train.nunique() < 2:
				raise ValueError(f"{model_name} requires at least two classes in the training partition.")
			pipeline = Pipeline([("preprocessor", make_preprocessor(x_train)), ("model", estimator)])
			LOGGER.info("Training %s on %d rows and evaluating on %d rows", model_name, len(train_idx), len(test_idx))
			pipeline.fit(x_train, y_train)
			joblib.dump(pipeline, models_dir / f"{model_name}.joblib")

			if task == "regression":
				predictions = pipeline.predict(x_test)
				metric_rows.extend([
					{"model": model_name, "task": task, "metric": "mae", "value": mean_absolute_error(y_test, predictions)},
					{"model": model_name, "task": task, "metric": "r_squared", "value": r2_score(y_test, predictions)},
				])
				save_regression_chart(y_test, predictions, model_name, charts_dir)
			else:
				predictions = pipeline.predict(x_test)
				probabilities = pipeline.predict_proba(x_test)
				record_classifier_metrics(model_name, y_test, predictions, probabilities, pipeline.named_steps["model"].classes_, metric_rows, charts_dir)

			if model_name in {"random_forest_regressor", "random_forest_classifier"}:
				preprocessor = pipeline.named_steps["preprocessor"]
				names = feature_names(preprocessor)
				importance = pipeline.named_steps["model"].feature_importances_
				if len(names) != len(importance):
					names = [f"transformed_feature_{i}" for i in range(len(importance))]
				pd.DataFrame({"feature": names, "importance": importance}).sort_values(
					"importance", ascending=False
				).to_csv(results_dir / f"{model_name}_feature_importance.csv", index=False)

		pd.DataFrame(metric_rows).to_csv(results_dir / "model_metrics.csv", index=False)
		LOGGER.info("Completed training and saved metrics, pipelines, and charts.")
	except Exception:
		LOGGER.exception("Supervised-learning pipeline failed.")
		raise


if __name__ == "__main__":
	main()
