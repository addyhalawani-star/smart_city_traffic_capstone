"""Generate visual summaries of the processed smart-city traffic data.

Running this module creates six PNG charts in ``capstone_part2/charts``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Required for non-interactive environments such as Codespaces.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# Resolve paths from this file instead of the shell's current working directory.
PART2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PART2_DIR.parent
DATA_PATH = PART2_DIR / "processed_traffic.csv"
OUTPUT_DIR = PART2_DIR / "charts"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
LOGGER = logging.getLogger(__name__)


def find_column(df: pd.DataFrame, preferred_names: tuple[str, ...]) -> str:
    """Find a column by exact name, then by a normalised name.

    This keeps the script tolerant of harmless naming differences such as
    underscores, hyphens, spaces, or capitalization.
    """
    normalised = {
        "".join(ch for ch in str(col).lower() if ch.isalnum()): str(col)
        for col in df.columns
    }
    for name in preferred_names:
        if name in df.columns:
            return str(name)
        key = "".join(ch for ch in name.lower() if ch.isalnum())
        if key in normalised:
            return normalised[key]
    raise KeyError(
        f"None of the expected columns {preferred_names} were found. "
        f"Available columns: {list(df.columns)}"
    )


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the processed traffic CSV and report basic validation details."""
    if not path.is_file():
        raise FileNotFoundError(f"Processed traffic data not found: {path}")

    LOGGER.info("Loading data from %s", path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("The processed traffic dataset is empty")

    LOGGER.info("Loaded %d rows and %d columns", len(df), len(df.columns))
    return df


def save_chart(fig: plt.Figure, filename: str) -> None:
    """Apply common finishing options and save a chart at 300 DPI."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    destination = OUTPUT_DIR / filename
    fig.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", destination)


def plot_hourly_traffic(df: pd.DataFrame, hour_col: str, traffic_col: str) -> None:
    """Plot average traffic volume by hour."""
    hourly = df.groupby(hour_col, observed=True)[traffic_col].mean().sort_index()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(x=hourly.index, y=hourly.values, marker="o", linewidth=2.5,
                 color="#2563EB", ax=ax)
    ax.fill_between(hourly.index, hourly.values, alpha=0.15, color="#2563EB")
    ax.set_title("Average Traffic Volume by Hour of Day", fontsize=15, pad=12)
    ax.set_xlabel("Hour of Day (24-hour)")
    ax.set_ylabel("Average Traffic Volume")
    ax.set_xticks(range(0, 24))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    save_chart(fig, "01_average_traffic_by_hour.png")


def plot_weekday_traffic(df: pd.DataFrame, day_col: str, traffic_col: str) -> None:
    """Plot average traffic volume in Monday-to-Sunday order."""
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    grouped = df.groupby(day_col, observed=True)[traffic_col].mean()
    grouped = grouped.reindex(order).dropna()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=grouped.index, y=grouped.values, hue=grouped.index,
                palette="Blues_r", legend=False, ax=ax)
    ax.set_title("Average Traffic Volume by Day of Week", fontsize=15, pad=12)
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Average Traffic Volume")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    save_chart(fig, "02_average_traffic_by_day.png")


def plot_weather_traffic(df: pd.DataFrame, weather_col: str, traffic_col: str) -> None:
    """Plot average traffic volume for each weather condition."""
    grouped = df.groupby(weather_col, observed=True)[traffic_col].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(x=grouped.index, y=grouped.values, hue=grouped.index,
                palette="viridis", legend=False, ax=ax)
    ax.set_title("Average Traffic Volume by Weather Condition", fontsize=15, pad=12)
    ax.set_xlabel("Weather Condition")
    ax.set_ylabel("Average Traffic Volume")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    save_chart(fig, "03_average_traffic_by_weather.png")


def plot_weekend_comparison(df: pd.DataFrame, traffic_col: str,
                            day_col: str = "") -> None:
    """Compare weekday and weekend traffic volume."""
    weekend_col = next((col for col in df.columns
                        if "weekend" in str(col).lower() or "isweek" in str(col).lower()), None)
    if weekend_col:
        values = df[weekend_col]
        if pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
            labels = values.map(lambda value: "Weekend" if bool(value) or str(value).lower() in {"yes", "weekend", "true", "1"} else "Weekday")
        else:
            labels = values.astype(str).str.title()
    elif day_col:
        weekday_names = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday"}
        labels = df[day_col].astype(str).str.strip().str.title().map(
            lambda day: "Weekend" if day not in weekday_names else "Weekday"
        )
    else:
        raise KeyError("No weekend indicator or day-of-week column is available")

    comparison = pd.DataFrame({"Period": labels, "Traffic Volume": df[traffic_col]})
    comparison = comparison.groupby("Period", observed=True)["Traffic Volume"].mean().reindex(["Weekday", "Weekend"])
    comparison = comparison.dropna()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=comparison.index, y=comparison.values, hue=comparison.index,
                palette={"Weekday": "#2563EB", "Weekend": "#F97316"}, legend=False, ax=ax)
    ax.set_title("Weekday Versus Weekend Traffic Comparison", fontsize=15, pad=12)
    ax.set_xlabel("Traffic Period")
    ax.set_ylabel("Average Traffic Volume")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    save_chart(fig, "04_weekday_vs_weekend.png")


def plot_temperature_scatter(df: pd.DataFrame, temp_col: str, traffic_col: str) -> None:
    """Plot temperature against traffic volume."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=df, x=temp_col, y=traffic_col, alpha=0.55,
                    s=35, color="#14B8A6", edgecolor="white", linewidth=0.3, ax=ax)
    sns.regplot(data=df, x=temp_col, y=traffic_col, scatter=False,
                color="#DC2626", line_kws={"linewidth": 2}, ax=ax)
    ax.set_title("Temperature Versus Traffic Volume", fontsize=15, pad=12)
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Traffic Volume")
    ax.grid(linestyle="--", alpha=0.35)
    save_chart(fig, "05_temperature_vs_traffic.png")


def plot_correlation_heatmap(df: pd.DataFrame, traffic_col: str) -> None:
    """Plot correlations among traffic volume and relevant numeric variables."""
    numeric = df.select_dtypes(include="number")
    if traffic_col not in numeric.columns:
        raise TypeError("The traffic volume column must be numerical")

    # Prioritize traffic-related columns while keeping the heatmap readable.
    relevant = [col for col in numeric.columns if any(
        word in str(col).lower()
        for word in ("traffic", "volume", "speed", "temperature", "temp",
                     "humidity", "rain", "wind", "hour", "delay")
    )]
    if traffic_col not in relevant:
        relevant.insert(0, traffic_col)
    if len(relevant) < 2:
        relevant = list(numeric.columns)
    correlations = numeric[relevant].corr()

    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(correlations, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, center=0, square=True,
                linewidths=0.6, cbar_kws={"label": "Correlation coefficient"}, ax=ax)
    ax.set_title("Correlation Heatmap of Traffic and Environmental Variables",
                 fontsize=15, pad=12)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    save_chart(fig, "06_correlation_heatmap.png")


def main() -> int:
    """Run all visualization tasks with clear, logged error handling."""
    sns.set_theme(style="whitegrid", context="notebook")
    try:
        df = load_data()

        traffic_col = find_column(df, ("traffic_volume", "traffic volume", "vehicle_count", "count", "volume"))
        hour_col = find_column(df, ("hour", "hour_of_day", "time_hour"))
        day_col = find_column(df, ("day_name", "day_of_week", "weekday", "day"))
        weather_col = find_column(df, ("weather_main", "weather_condition", "weather", "weather_status", "condition"))
        temp_col = find_column(df, ("temp_celsius", "temperature", "temperature_c", "temp", "temperature_f"))

        df[traffic_col] = pd.to_numeric(df[traffic_col], errors="coerce")
        df[temp_col] = pd.to_numeric(df[temp_col], errors="coerce")

        plot_hourly_traffic(df, hour_col, traffic_col)
        plot_weekday_traffic(df, day_col, traffic_col)
        plot_weather_traffic(df, weather_col, traffic_col)
        plot_weekend_comparison(df, traffic_col, day_col)
        plot_temperature_scatter(df, temp_col, traffic_col)
        plot_correlation_heatmap(df, traffic_col)

        LOGGER.info("All six charts were created in %s", OUTPUT_DIR)
        return 0
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        LOGGER.error("Visualization failed: %s", exc)
        return 1
    except Exception as exc:
        LOGGER.exception("Unexpected error while creating charts: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
