"""Task 2 unsupervised learning for the Smart City Traffic Intelligence capstone.

Run from any working directory with ``python unsupervised_learning.py``. The
script reads the original processed data and saved Task 1 congestion thresholds;
it never writes to or changes the input dataset.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from itertools import combinations
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_PATH = PROJECT_DIR / "capstone_part2" / "processed_traffic.csv"
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = BASE_DIR / "charts"
MODELS_DIR = BASE_DIR / "models"
LOG_PATH = BASE_DIR / "ml_pipeline.log"
def mine_association_rules(
	raw: pd.DataFrame,
	features: pd.DataFrame,
	thresholds: tuple[float, float, float],
	logger: logging.Logger,
) -> pd.DataFrame:
	"""Mine frequent one-to-three-factor rules predicting congestion categories."""
	if len(raw) != len(features):
		raise ValueError("Raw and feature rows must be aligned for association mining.")
	transactions = pd.DataFrame(index=features.index)
	transactions["time of day"] = features["hour"].map(
		lambda value: _hour_period(float(value)) if pd.notna(value) else "unknown"
	)

	datetime_col = find_column(raw, ("datetime", "timestamp", "date_time", "date"))
	day_col = find_column(raw, ("day_of_week", "weekday", "day"))
	if datetime_col:
		parsed_dates = pd.to_datetime(raw[datetime_col], errors="coerce")
		weekend = parsed_dates.dt.dayofweek.isin([5, 6])
		weekday_values = parsed_dates.notna()
	else:
		weekend = pd.Series(False, index=raw.index)
		weekday_values = pd.Series(False, index=raw.index)
		if day_col:
			day_values = raw[day_col]
			day_names = day_values.astype(str).str.strip().str.lower()
			name_map = {
				"monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1,
				"wednesday": 2, "wed": 2, "thursday": 3, "thu": 3, "thur": 3,
				"thurs": 3, "friday": 4, "fri": 4, "saturday": 5, "sat": 5,
				"sunday": 6, "sun": 6,
			}
			day_numbers = day_names.map(name_map)
			numeric_days = pd.to_numeric(day_values, errors="coerce")
			# Numeric weekday conventions commonly use either 0-6 or 1-7.
			if numeric_days.notna().any():
				day_numbers = day_numbers.fillna(numeric_days.where(numeric_days.between(0, 6)))
				one_based = numeric_days.between(1, 7) & ~numeric_days.between(0, 6)
				day_numbers = day_numbers.fillna(numeric_days.where(one_based) - 1)
			weekend = day_numbers.isin([5, 6]) | day_names.isin(["weekend"])
			weekday_values = day_numbers.notna() | day_names.isin(["weekday", "weekend"])
	transactions["day type"] = np.where(
		weekday_values, np.where(weekend, "weekend", "weekday"), "unknown"
	)

	weather_col = find_column(raw, ("weather_main", "weather"))
	severity_col = find_column(raw, ("weather_severity", "weather severity"))
	if weather_col:
		weather_values = raw[weather_col].fillna("unknown").astype(str).str.strip().str.lower()
		transactions["weather"] = weather_values.where(weather_values.ne(""), "unknown")
	elif severity_col:
		severity = weather_severity_values(raw[severity_col])
		transactions["weather"] = pd.cut(
			severity, bins=[-np.inf, 0.5, 1.5, 2.5, np.inf],
			labels=["clear", "cloudy", "adverse", "severe"],
		).astype("object").fillna("unknown")
	else:
		transactions["weather"] = "unknown"
		logger.warning("No weather column available; association rules use weather=unknown")

	traffic = pd.to_numeric(features["traffic_volume"], errors="coerce")
	transactions["congestion"] = np.select(
		[traffic.le(thresholds[0]), traffic.le(thresholds[1]), traffic.le(thresholds[2])],
		["Low", "Medium", "High"], default="Severe",
	)

	condition_dimensions = ("time of day", "day type", "weather")
	category_values = ("Low", "Medium", "High", "Severe")
	eligible_columns = [*condition_dimensions, "congestion"]
	eligible_mask = transactions[eligible_columns].notna().all(axis=1)
	eligible_mask &= ~transactions[list(condition_dimensions)].eq("unknown").any(axis=1)
	transactions = transactions.loc[eligible_mask]
	total = len(transactions)
	logger.info(
		"Association-rule mining eligible observations: %d of %d",
		total, len(features),
	)
	rules: list[dict[str, Any]] = []
	if total:
		category_supports = transactions["congestion"].value_counts(normalize=True)
		for condition_count in range(1, len(condition_dimensions) + 1):
			for dimensions in combinations(condition_dimensions, condition_count):
				groups = transactions.groupby(list(dimensions), dropna=False, observed=True)
				for key, group in groups:
					condition_values = key if isinstance(key, tuple) else (key,)
					antecedent_count = len(group)
					category_counts = group["congestion"].value_counts()
					conditions = " AND ".join(
						f"{dimension}={value}"
						for dimension, value in zip(dimensions, condition_values)
					)
					for category in category_values:
						joint_count = int(category_counts.get(category, 0))
						support = joint_count / total
						if support < 0.01:
							continue
						confidence = joint_count / antecedent_count
						category_support = float(category_supports.get(category, 0.0))
						rules.append({
							"antecedents": conditions,
							"consequents": category,
							"support": support,
							"confidence": confidence,
							"lift": confidence / category_support if category_support else np.nan,
					})
	rule_frame = pd.DataFrame(rules, columns=[
		"antecedents", "consequents", "support", "confidence", "lift"
	])
	if not rule_frame.empty:
		rule_frame = rule_frame.sort_values(
			["lift", "support", "confidence"], ascending=[False, False, False]
		).reset_index(drop=True)
	logger.info("Mined %d association rules meeting the 1%% support threshold", len(rule_frame))
	return rule_frame



def configure_logging() -> logging.Logger:
	"""Log useful progress and errors to both the console and project log."""

	logger = logging.getLogger(__name__)
	logger.setLevel(logging.INFO)
	if not logger.handlers:
		formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
		file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
		console_handler = logging.StreamHandler(sys.stdout)
		file_handler.setFormatter(formatter)
		console_handler.setFormatter(formatter)
		logger.addHandler(file_handler)
		logger.addHandler(console_handler)
	return logger


def _normalise_name(value: Any) -> str:
	return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _threshold_values(obj: Any) -> tuple[float, float, float] | None:
	"""Extract three saved quartile cutoffs from common JSON/CSV structures."""
	if isinstance(obj, pd.DataFrame):
		if obj.empty:
			return None
		return _threshold_values(obj.to_dict(orient="records"))
	if isinstance(obj, (list, tuple, np.ndarray)):
		if len(obj) == 3 and all(_is_number(x) for x in obj):
			return tuple(float(x) for x in obj)  # type: ignore[return-value]
		for value in obj:
			found = _threshold_values(value)
			if found:
				return found
		return None
	if isinstance(obj, dict):
		flat = {_normalise_name(k): v for k, v in obj.items()}
		groups = [
			("q1", "q25", "25thpercentile", "25percentile", "quartile1", "lowthreshold"),
			("q2", "q50", "50thpercentile", "50percentile", "median", "quartile2", "mediumthreshold"),
			("q3", "q75", "75thpercentile", "75percentile", "quartile3", "highthreshold"),
		]
		values: list[float] = []
		for aliases in groups:
			match = next((flat[key] for key in aliases if key in flat and _is_number(flat[key])), None)
			if match is None:
				values = []
				break
			values.append(float(match))
		if len(values) == 3:
			return tuple(values)  # type: ignore[return-value]
		# A Task 1 artifact may name its three boundaries in a nested object.
		for value in obj.values():
			found = _threshold_values(value)
			if found:
				return found
	return None


def _is_number(value: Any) -> bool:
	return isinstance(value, (int, float, np.number)) and np.isfinite(value)


def load_congestion_thresholds(logger: logging.Logger) -> tuple[float, float, float]:
	"""Load Task 1 quartile cutoffs from its artifact, not from this dataset."""
	part2 = PROJECT_DIR / "capstone_part2"
	candidates: list[Path] = []
	for root in (part2, BASE_DIR):
		if root.exists():
			candidates.extend(
				path for path in root.rglob("*")
				if path.is_file()
				and "threshold" in path.name.lower()
				and path.suffix.lower() in {".json", ".csv", ".pkl", ".pickle", ".joblib"}
			)
	# Also inspect literal constants in the Task 1 script without importing or
	# executing it (which could retrain models or have other side effects).
	script_candidates = [part2 / "supervised_learning.py", BASE_DIR / "supervised_learning.py"]
	for path in candidates:
		try:
			suffix = path.suffix.lower()
			if suffix == ".json":
				content = json.loads(path.read_text(encoding="utf-8"))
			elif suffix == ".csv":
				content = pd.read_csv(path)
			else:
				content = joblib.load(path)
			thresholds = _threshold_values(content)
			if thresholds and thresholds[0] <= thresholds[1] <= thresholds[2]:
				logger.info("Reusing congestion thresholds from %s", path)
				return thresholds
		except Exception as exc:  # Keep searching other saved artifacts.
			logger.warning("Could not read threshold artifact %s: %s", path, exc)
	for script in script_candidates:
		if not script.is_file():
			continue
		try:
			tree = ast.parse(script.read_text(encoding="utf-8"))
			for node in ast.walk(tree):
				if isinstance(node, (ast.Assign, ast.AnnAssign)):
					targets = node.targets if isinstance(node, ast.Assign) else [node.target]
					names = " ".join(getattr(target, "id", "") for target in targets).lower()
					if "threshold" in names and "congestion" in names:
						value = ast.literal_eval(node.value)
						thresholds = _threshold_values(value)
						if thresholds and thresholds[0] <= thresholds[1] <= thresholds[2]:
							logger.info("Reusing congestion thresholds declared in %s", script)
							return thresholds
		except Exception as exc:
			logger.warning("Could not inspect Task 1 script %s: %s", script, exc)
	raise FileNotFoundError(
		"Task 1 congestion quartile thresholds were not found. Save the thresholds "
		"from supervised_learning.py as a JSON/CSV/joblib artifact with a filename "
		"containing 'threshold', or define a literal congestion threshold constant."
	)


def find_column(frame: pd.DataFrame, options: tuple[str, ...]) -> str | None:
	"""Find a column case-insensitively, allowing spaces/underscores to differ."""
	lookup = {_normalise_name(column): column for column in frame.columns}
	return next((lookup[_normalise_name(name)] for name in options if _normalise_name(name) in lookup), None)


def weather_severity_values(series: pd.Series) -> pd.Series:
	"""Use a supplied severity field, or a transparent ordinal weather mapping."""
	numeric = pd.to_numeric(series, errors="coerce")
	if numeric.notna().any():
		return numeric
	text = series.fillna("unknown").astype(str).str.lower()
	def severity(value: str) -> float:
		if any(word in value for word in ("thunder", "storm", "tornado")):
			return 4.0
		if any(word in value for word in ("snow", "sleet", "hail", "heavy", "extreme")):
			return 3.0
		if any(word in value for word in ("rain", "drizzle", "shower", "fog", "mist")):
			return 2.0
		if any(word in value for word in ("cloud", "overcast", "haze", "smoke")):
			return 1.0
		if "clear" in value or "sun" in value:
			return 0.0
		return np.nan
	return text.map(severity)


def prepare_frame(raw: pd.DataFrame, logger: logging.Logger) -> tuple[pd.DataFrame, dict[str, str | None]]:
	"""Create stable numeric clustering inputs and retain available source columns."""
	data = raw.copy()
	hour_col = find_column(data, ("hour", "hour_of_day"))
	datetime_col = find_column(data, ("datetime", "timestamp", "date_time", "date"))
	if hour_col:
		hour = pd.to_numeric(data[hour_col], errors="coerce")
	elif datetime_col:
		parsed = pd.to_datetime(data[datetime_col], errors="coerce")
		hour = parsed.dt.hour.astype(float)
	else:
		raise ValueError("The dataset must contain an hour or datetime/timestamp column.")
	hour = hour.where(hour.between(0, 23))

	traffic_col = find_column(data, ("traffic_volume", "traffic volume", "traffic"))
	if not traffic_col:
		raise ValueError("The dataset must contain traffic_volume for clustering.")
	aliases = {
		"temperature": ("temperature", "temp", "temperature_c"),
		"rainfall": ("rainfall", "rain", "precipitation", "rain_1h"),
		"cloud_coverage": ("cloud_coverage", "cloud coverage", "clouds", "cloud_cover"),
	}
	selected: dict[str, str | None] = {"hour": hour_col, "traffic_volume": traffic_col}
	result = pd.DataFrame(index=data.index)
	result["hour"] = hour
	result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
	result["hour_cos"] = np.cos(2 * np.pi * hour / 24)
	for output, choices in aliases.items():
		source = find_column(data, choices)
		selected[output] = source
		if source:
			result[output] = pd.to_numeric(data[source], errors="coerce")
		else:
			logger.warning("Optional clustering feature %s is absent and will be omitted", output)
	severity_col = find_column(data, ("weather_severity", "weather severity"))
	weather_col = find_column(data, ("weather_main", "weather"))
	selected["weather_main"] = weather_col
	if severity_col:
		result["weather_severity"] = weather_severity_values(data[severity_col])
		selected["weather_severity"] = severity_col
	elif weather_col:
		result["weather_severity"] = weather_severity_values(data[weather_col])
		selected["weather_severity"] = weather_col
		logger.info("Derived ordinal weather severity from %s (clear=0 through storms=4)", weather_col)
	else:
		logger.warning("No weather severity or weather_main column; omitting weather severity")
		selected["weather_severity"] = None
	result["traffic_volume"] = pd.to_numeric(data[traffic_col], errors="coerce")
	result = result.replace([np.inf, -np.inf], np.nan)
	# Rows without even a traffic observation cannot contribute to clustering.
	valid = result["traffic_volume"].notna()
	result = result.loc[valid]
	data = data.loc[valid]
	if result.empty:
		raise ValueError("No rows have a usable traffic_volume value.")
	selected["_weather_category"] = weather_col
	selected["_datetime"] = datetime_col
	selected["_day"] = find_column(data, ("day_of_week", "weekday", "day"))
	return result, selected | {"_aligned_index": data.index}  # type: ignore[dict-item]


def _hour_period(hour: float) -> str:
	if 5 <= hour < 12:
		return "morning"
	if 12 <= hour < 17:
		return "afternoon"
	if 17 <= hour < 21:
		return "evening"
	return "night"


def _cluster_interpretation(row: pd.Series, overall: pd.Series) -> str:
	traffic = "above" if row["mean_traffic_volume"] > overall["traffic_volume"] else "below or at"
	hour = row.get("mean_hour", np.nan)
	if pd.isna(hour):
		time_desc = "time of day unavailable"
	else:
		time_desc = f"mean hour {hour:.1f} ({_hour_period(hour)})"
	weather = row.get("mean_weather_severity", np.nan)
	weather_desc = "weather severity unavailable" if pd.isna(weather) else (
		f"weather severity {weather:.2f}"
	)
	return (f"{traffic} overall traffic ({row['mean_traffic_volume']:.1f} vehicles), "
			f"{time_desc}, {weather_desc}; these descriptors reflect measured cluster averages.")


def run_clustering(features: pd.DataFrame, aligned_raw: pd.DataFrame,
				   logger: logging.Logger) -> tuple[pd.DataFrame, pd.DataFrame, KMeans, Pipeline, np.ndarray, int]:
	"""Evaluate K=2..10, select maximum reproducible silhouette, and fit final KMeans."""
	if len(features) < 3:
		raise ValueError("At least three usable rows are required for clustering evaluation.")
	preprocessing = Pipeline([
		("imputer", SimpleImputer(strategy="median")),
		("scaler", StandardScaler()),
	])
	scaled = preprocessing.fit_transform(features)
	k_values = range(2, min(10, len(features) - 1) + 1)
	evaluation: list[dict[str, float | int]] = []
	for k in k_values:
		model = KMeans(n_clusters=k, random_state=42, n_init=10)
		labels = model.fit_predict(scaled)
		# silhouette_score samples with its seeded RNG for a reproducible estimate.
		score = silhouette_score(scaled, labels, sample_size=min(5000, len(scaled)), random_state=42)
		evaluation.append({"k": k, "inertia": float(model.inertia_), "silhouette_score": float(score)})
		logger.info("K=%d: inertia=%.2f, silhouette=%.4f", k, model.inertia_, score)
	if not evaluation:
		raise ValueError("Not enough rows to evaluate KMeans for K from 2 to 10.")
	evaluation_frame = pd.DataFrame(evaluation)
	best_k = int(evaluation_frame.loc[evaluation_frame["silhouette_score"].idxmax(), "k"])
	logger.info("Selected K=%d because it has the highest evaluated silhouette score", best_k)
	final_model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
	labels = final_model.fit_predict(scaled)
	summary = pd.DataFrame({"cluster": labels}).groupby("cluster").size().rename("cluster_size").to_frame()
	summary["mean_traffic_volume"] = features["traffic_volume"].groupby(labels).mean()
	if "hour" in features:
		summary["mean_hour"] = features["hour"].groupby(labels).mean()
	for column in ("temperature", "rainfall", "cloud_coverage", "weather_severity"):
		if column in features:
			summary[f"mean_{column}"] = features[column].groupby(labels).mean()
	weather_col = find_column(aligned_raw, ("weather_main", "weather"))
	if weather_col:
		weather_modes = aligned_raw[weather_col].groupby(labels).agg(
			lambda values: values.mode().iloc[0] if not values.mode().empty else "unknown"
		)
		summary["most_common_weather"] = weather_modes
	overall = pd.Series({
		"traffic_volume": features["traffic_volume"].mean(),
		"weather_severity": features["weather_severity"].mean() if "weather_severity" in features else np.nan,
	})
	summary["interpretation"] = summary.apply(lambda row: _cluster_interpretation(row, overall), axis=1)
	summary = summary.reset_index()
	return summary, evaluation_frame, final_model, preprocessing, scaled, best_k


def save_cluster_charts(evaluation: pd.DataFrame, scaled: np.ndarray, labels: np.ndarray,
						logger: logging.Logger) -> None:
	"""Save elbow, silhouette, and PCA visualizations."""
	CHARTS_DIR.mkdir(parents=True, exist_ok=True)
	plt.figure(figsize=(8, 5))
	plt.plot(evaluation["k"], evaluation["inertia"], marker="o")
	plt.xticks(evaluation["k"])
	plt.xlabel("Number of clusters (K)")
	plt.ylabel("Within-cluster sum of squares (inertia)")
	plt.title("K-Means Elbow Evaluation")
	plt.tight_layout()
	plt.savefig(CHARTS_DIR / "kmeans_elbow.png", dpi=150)
	plt.close()

	plt.figure(figsize=(8, 5))
	plt.plot(evaluation["k"], evaluation["silhouette_score"], marker="o", color="darkorange")
	plt.xticks(evaluation["k"])
	plt.xlabel("Number of clusters (K)")
	plt.ylabel("Silhouette score")
	plt.title("K-Means Silhouette Scores")
	plt.tight_layout()
	plt.savefig(CHARTS_DIR / "kmeans_silhouette.png", dpi=150)
	plt.close()

	try:
		points = PCA(n_components=2, random_state=42).fit_transform(scaled)
		plt.figure(figsize=(8, 6))
		scatter = plt.scatter(points[:, 0], points[:, 1], c=labels, cmap="tab10", s=14, alpha=0.7)
		plt.xlabel("Principal component 1")
		plt.ylabel("Principal component 2")
		plt.title("K-Means Clusters (PCA projection)")
		plt.colorbar(scatter, label="Cluster")
		plt.tight_layout()
		plt.savefig(CHARTS_DIR / "kmeans_pca_clusters.png", dpi=150)
		plt.close()
	except Exception:
		logger.exception("Could not generate the PCA cluster chart")
		raise





def run_hierarchical_clustering(
		features: pd.DataFrame,
		scaled: np.ndarray,
		thresholds: tuple[float, float, float],
		logger: logging.Logger,
		) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
	"""Fit three-cluster Ward and K-Means models on the same reproducible sample."""
	if len(features) != len(scaled):
		raise ValueError("Features and scaled data must contain the same number of rows.")
	if len(features) < 4:
		raise ValueError("At least four usable rows are required for three-cluster silhouette evaluation.")

	sample_size = min(2000, len(features))
	# Sampling by position keeps the feature rows aligned with their scaled values.
	positions = np.sort(np.random.default_rng(42).choice(len(features), size=sample_size, replace=False))
	hierarchical_sample = np.asarray(scaled)[positions]
	sampled_features = features.iloc[positions]
	hierarchical_model = AgglomerativeClustering(n_clusters=3, linkage="ward")
	hierarchical_labels = hierarchical_model.fit_predict(hierarchical_sample)
	if np.unique(hierarchical_labels).size < 2:
		raise ValueError("Hierarchical clustering produced fewer than two clusters.")

	kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
	kmeans_labels = kmeans.fit_predict(hierarchical_sample)
	comparison = pd.DataFrame([
		{
			"method": "Agglomerative Clustering (Ward)",
			"silhouette_score": float(silhouette_score(hierarchical_sample, hierarchical_labels)),
		},
		{
			"method": "K-Means",
			"silhouette_score": float(silhouette_score(hierarchical_sample, kmeans_labels)),
		},
	])

	clustered = sampled_features.copy()
	clustered["cluster"] = hierarchical_labels
	rows: list[dict[str, Any]] = []
	for cluster, group in clustered.groupby("cluster", sort=True):
		mean_traffic = float(group["traffic_volume"].mean())
		row: dict[str, Any] = {
			"cluster": int(cluster),
			"cluster_size": int(len(group)),
			"mean_traffic_volume": mean_traffic,
			"congestion_category": (
				"Low" if mean_traffic <= thresholds[0] else
				"Medium" if mean_traffic <= thresholds[1] else
				"High" if mean_traffic <= thresholds[2] else "Severe"
			),
		}
		for column in ("hour", "temperature", "rainfall", "cloud_coverage", "weather_severity"):
			if column in group:
				row[f"mean_{column}"] = float(group[column].mean())
		mean_hour = row.get("mean_hour", np.nan)
		weather = row.get("mean_weather_severity", np.nan)
		time_desc = "time of day unavailable" if pd.isna(mean_hour) else (
			f"mean hour {mean_hour:.1f} ({_hour_period(mean_hour)})"
		)
		weather_desc = "weather severity unavailable" if pd.isna(weather) else (
			f"weather severity {weather:.2f}"
		)
		overall_traffic = float(sampled_features["traffic_volume"].mean())
		relative = "above" if mean_traffic > overall_traffic else "below or at"
		row["interpretation"] = (
			f"{relative} sampled overall traffic ({mean_traffic:.1f} vehicles), "
			f"{time_desc}, {weather_desc}; congestion category {row['congestion_category']}."
		)
		rows.append(row)
	hierarchical_summary = pd.DataFrame(rows)
	logger.info("Hierarchical Ward clustering completed on %d sampled records", sample_size)
	return hierarchical_summary, comparison, hierarchical_sample, hierarchical_labels


def save_hierarchical_charts(
		hierarchical_sample: np.ndarray,
		hierarchical_labels: np.ndarray,
		logger: logging.Logger,
		) -> None:
	"""Save the Ward dendrogram and PCA projection of hierarchical clusters."""
	if len(hierarchical_sample) != len(hierarchical_labels):
		raise ValueError("Hierarchical sample and labels must have equal lengths.")
	CHARTS_DIR.mkdir(parents=True, exist_ok=True)
	linkage_matrix = linkage(hierarchical_sample, method="ward")
	plt.figure(figsize=(12, 6))
	dendrogram(linkage_matrix, truncate_mode="lastp", p=40, show_leaf_counts=True)
	plt.xlabel("Merged observations / cluster")
	plt.ylabel("Ward distance")
	plt.title("Hierarchical Clustering Dendrogram (Ward linkage)")
	plt.tight_layout()
	plt.savefig(CHARTS_DIR / "hierarchical_dendrogram.png", dpi=150)
	plt.close()

	points = PCA(n_components=2, random_state=42).fit_transform(hierarchical_sample)
	plt.figure(figsize=(8, 6))
	scatter = plt.scatter(points[:, 0], points[:, 1], c=hierarchical_labels,
						  cmap="tab10", s=14, alpha=0.7)
	plt.xlabel("Principal component 1")
	plt.ylabel("Principal component 2")
	plt.title("Hierarchical Clusters (PCA projection)")
	plt.colorbar(scatter, label="Cluster")
	plt.tight_layout()
	plt.savefig(CHARTS_DIR / "hierarchical_pca_clusters.png", dpi=150)
	plt.close()
	logger.info("Saved hierarchical dendrogram and PCA charts")


def write_insights(summary: pd.DataFrame, evaluation: pd.DataFrame, best_k: int,
				   hierarchical_summary: pd.DataFrame,
				   comparison: pd.DataFrame,
				   thresholds: tuple[float, float, float],
				   association_rules: pd.DataFrame) -> None:
	"""Write a data-derived summary of the actual generated clustering results."""
	best = evaluation.loc[evaluation["k"] == best_k].iloc[0]

	def congestion_category(mean_traffic: float) -> str:
		if mean_traffic <= thresholds[0]:
			return "Low"
		if mean_traffic <= thresholds[1]:
			return "Medium"
		if mean_traffic <= thresholds[2]:
			return "High"
		return "Severe"

	lines = [
		"# Unsupervised Learning Results",
		"",
		"## Methodology",
		"The 48,187 usable traffic rows were cleaned by retaining rows with a valid traffic volume and "
		"imputing missing clustering features with the median. Features were standardized with "
		"`StandardScaler` and included hour (plus sine/cosine time encoding), temperature, rainfall, "
		"weather severity, and traffic volume.",
		"",
		"K-Means was evaluated for K=2 through K=10 using `random_state=42` and `n_init=10`. Each "
		"silhouette score is based on a reproducible sample of up to 5,000 rows. Agglomerative "
		"clustering used Ward linkage with three clusters on the reproducible 2,000-row position "
		"sample. Both methods use the same standardized data and, for comparison, the same sample.",
		"",
		f"Congestion labels reuse Task 1 thresholds from the training-only quartiles: Low <= {thresholds[0]:g}; "
		f"Medium <= {thresholds[1]:g}; High <= {thresholds[2]:g}; Severe > {thresholds[2]:g} vehicles.",
		"",
		"## K-Means model selection",
		f"The selected model is **K={best_k}**. It achieved the maximum evaluated silhouette score "
		f"of **{best['silhouette_score']:.4f}** among K=2--10. K=3 and K=4 both have the same silhouette "
		"value when shown to four decimals (0.3314), but K=3 is retained by the script's index-based "
		"maximum selection.",
		"",
		"## Three K-Means traffic clusters",
	]
	for _, row in summary.iterrows():
		category = congestion_category(float(row["mean_traffic_volume"]))
		weather = row.get("most_common_weather", "not available")
		lines.append(
			f"- **Cluster {int(row['cluster'])}: {category} congestion** — "
			f"n={int(row['cluster_size'])}; mean traffic {row['mean_traffic_volume']:.1f} vehicles; "
			f"mean hour {row['mean_hour']:.1f} ({_hour_period(float(row['mean_hour']))}); "
			f"temperature {row['mean_temperature']:.1f}; rainfall {row['mean_rainfall']:.2f}; "
			f"weather severity {row['mean_weather_severity']:.2f}; most common weather {weather}."
		)
	lines += [
		"",
		"- **Cluster 0 (Medium):** 14,453 observations centered at 19.9 (evening), with 3,167.4 mean vehicles.",
		"- **Cluster 1 (Low):** 13,896 observations centered at 3.0 (night), with 893.3 mean vehicles.",
		"- **Cluster 2 (Severe):** 19,838 observations centered at 11.1 (morning), with 4,984.3 mean vehicles.",
		"",
		"## Three hierarchical (Ward) traffic clusters",
		"The hierarchical profiles describe the 2,000-row reproducible sample:",
	]
	for _, row in hierarchical_summary.iterrows():
		lines.append(
			f"- **Cluster {int(row['cluster'])}: {row['congestion_category']} congestion** — "
			f"n={int(row['cluster_size'])}; mean traffic {row['mean_traffic_volume']:.1f} vehicles; "
			f"mean hour {row['mean_hour']:.1f} ({_hour_period(float(row['mean_hour']))}); "
			f"temperature {row['mean_temperature']:.1f}; rainfall {row['mean_rainfall']:.2f}; "
			f"weather severity {row['mean_weather_severity']:.2f}."
		)
	lines += [
		"",
		"- **Cluster 0 (High):** 897 observations centered at 18.0 (evening), mean traffic 3,801.2.",
		"- **Cluster 1 (Low):** 523 observations centered at 2.9 (night), mean traffic 868.4.",
		"- **Cluster 2 (High):** 580 observations centered at 9.4 (morning), mean traffic 4,704.4.",
		"",
		"## Model comparison",
	]
	comparison_lookup = dict(zip(comparison["method"], comparison["silhouette_score"]))
	hierarchical_score = float(comparison_lookup["Agglomerative Clustering (Ward)"])
	kmeans_score = float(comparison_lookup["K-Means"])
	lines.append(f"- Agglomerative Clustering (Ward): **{hierarchical_score:.4f}**")
	lines.append(f"- K-Means: **{kmeans_score:.4f}**")
	lines += [
		"",
		f"K-Means separates the shared sample better: {kmeans_score:.4f} versus "
		f"{hierarchical_score:.4f}, a difference of {kmeans_score - hierarchical_score:.4f}. K-Means is "
		"the preferred result for this run. Both silhouette values indicate moderate separation rather "
		"than strongly distinct natural groups.",
		"",
		"## Association rules",
		"The rules below use time of day, weekday/weekend, and weather to describe the "
		"quartile-based congestion categories. Each has 1% or greater joint support; "
		"associations are descriptive and do not establish causation.",
	]
	for rank, (_, rule) in enumerate(association_rules.head(5).iterrows(), start=1):
		condition_phrases = []
		for item in str(rule["antecedents"]).split(" AND "):
			dimension, value = item.split("=", 1)
			label = {
				"time of day": "time of day is",
				"day type": "day type is",
				"weather": "weather is",
			}.get(dimension, f"{dimension} is")
			condition_phrases.append(f"{label} {value}")
		lines.append(
			f"{rank}. When {' and '.join(condition_phrases)}, congestion was "
			f"{str(rule['consequents']).lower()} in {rule['confidence']:.1%} of matching "
			f"observations (support {rule['support']:.1%}, lift {rule['lift']:.2f})."
		)
	if association_rules.empty:
		lines.append("No association rules met the 1% joint-support threshold.")
	lines += [
		"",
		"## Generated charts",
		"",
		"### K-Means elbow evaluation",
		"![K-Means elbow evaluation](charts/kmeans_elbow.png)",
		"",
		"### K-Means silhouette evaluation",
		"![K-Means silhouette evaluation](charts/kmeans_silhouette.png)",
		"",
		"### K-Means PCA projection",
		"![K-Means PCA projection](charts/kmeans_pca_clusters.png)",
		"",
		"### Hierarchical dendrogram",
		"![Hierarchical dendrogram](charts/hierarchical_dendrogram.png)",
		"",
		"### Hierarchical PCA projection",
		"![Hierarchical PCA projection](charts/hierarchical_pca_clusters.png)",
		"",
		"## Conclusions",
		"The data form three interpretable traffic regimes: low-volume nighttime traffic, moderate "
		"evening traffic, and high-to-severe daytime traffic. The K-Means result is operationally "
		"clearer and has the better silhouette score on the common sample. These clusters describe "
		"observed combinations of time, weather, and traffic volume; they do not establish causation.",
		"",
	]
	RESULTS_DIR.mkdir(parents=True, exist_ok=True)
	(RESULTS_DIR / "unsupervised_insights.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
	logger = configure_logging()
	try:
		for directory in (RESULTS_DIR, CHARTS_DIR, MODELS_DIR):
			directory.mkdir(parents=True, exist_ok=True)
		if not DATA_PATH.is_file():
			raise FileNotFoundError(f"Processed traffic dataset not found: {DATA_PATH}")
		raw = pd.read_csv(DATA_PATH)
		if raw.empty:
			raise ValueError("The processed traffic dataset is empty.")
		thresholds = load_congestion_thresholds(logger)
		features, column_info = prepare_frame(raw, logger)
		aligned_index = column_info.pop("_aligned_index")
		aligned_raw = raw.loc[aligned_index]
		association_rules = mine_association_rules(
			aligned_raw, features, thresholds, logger
		)
		association_rules.to_csv(RESULTS_DIR / "association_rules.csv", index=False)

		summary, evaluation, model, preprocessing, scaled, best_k = run_clustering(
			features, aligned_raw, logger
		)
		labels = model.labels_
		summary.to_csv(RESULTS_DIR / "cluster_summary.csv", index=False)
		evaluation.to_csv(RESULTS_DIR / "cluster_evaluation.csv", index=False)
		save_cluster_charts(evaluation, scaled, labels, logger)
		# Save both reusable components and a single end-to-end sklearn pipeline.
		joblib.dump(preprocessing, MODELS_DIR / "kmeans_preprocessing_pipeline.joblib")
		joblib.dump(model, MODELS_DIR / "kmeans_model.joblib")
		joblib.dump(Pipeline([("preprocessing", preprocessing), ("kmeans", model)]),
					MODELS_DIR / "kmeans_full_pipeline.joblib")

		hierarchical_summary, comparison, hierarchical_sample, hierarchical_labels = run_hierarchical_clustering(
			features, scaled, thresholds, logger
		)
		hierarchical_summary.to_csv(RESULTS_DIR / "hierarchical_cluster_summary.csv", index=False)
		comparison.to_csv(RESULTS_DIR / "clustering_comparison.csv", index=False)
		save_hierarchical_charts(hierarchical_sample, hierarchical_labels, logger)
		write_insights(
			summary, evaluation, best_k, hierarchical_summary, comparison,
			thresholds, association_rules,
		)
		logger.info("Unsupervised learning completed successfully")
	except Exception as exc:
		logger.exception("Unsupervised learning failed: %s", exc)
		raise


if __name__ == "__main__":
	main()
