import sqlite3
from pathlib import Path

import pandas as pd


# Locate project files relative to this script so the code works from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "traffic.db"
OUTPUT_PATH = Path(__file__).resolve().parent / "descriptive_statistics_results.csv"


# Read the traffic table into a pandas DataFrame.
with sqlite3.connect(DB_PATH) as connection:
    traffic = pd.read_sql_query("SELECT * FROM traffic", connection)

# Convert the relevant columns to numeric values and exclude missing values.
volume = pd.to_numeric(traffic["traffic_volume"], errors="coerce").dropna()
temperature = pd.to_numeric(traffic["temp"], errors="coerce")

# Calculate descriptive statistics for traffic_volume.
volume_values = {
    "Mean": volume.mean(),
    "Median": volume.median(),
    "Sample Standard Deviation": volume.std(ddof=1),
    "Sample Variance": volume.var(ddof=1),
    "Minimum": volume.min(),
    "Maximum": volume.max(),
    "Range": volume.max() - volume.min(),
}

# Pearson correlation before removing invalid zero-Kelvin temperatures.
traffic_data = pd.DataFrame({
    "traffic_volume": volume,
    "temperature": temperature,
}).dropna()
correlation_before = traffic_data["temperature"].corr(
    traffic_data["traffic_volume"]
)

# Invalid zero-Kelvin readings are removed for the filtered correlation.
valid_data = traffic_data[traffic_data["temperature"] != 0]
correlation_after = valid_data["temperature"].corr(
    valid_data["traffic_volume"]
)


def correlation_description(correlation):
    """Describe the strength and direction of a Pearson correlation."""
    absolute_value = abs(correlation)
    if absolute_value < 0.20:
        strength = "very weak"
    elif absolute_value < 0.40:
        strength = "weak"
    elif absolute_value < 0.60:
        strength = "moderate"
    elif absolute_value < 0.80:
        strength = "strong"
    else:
        strength = "very strong"

    direction = "positive" if correlation > 0 else "negative"
    if correlation == 0:
        direction = "no"
    return f"{strength} {direction} correlation"


results = pd.DataFrame(
    list(volume_values.items())
    + [
        ("Correlation Before Filtering Zero Kelvin", correlation_before),
        ("Correlation After Filtering Zero Kelvin", correlation_after),
    ],
    columns=["Statistic", "Value"],
)

print(results.to_string(index=False))
print("\nCorrelation interpretation:")
print(f"Before filtering: {correlation_description(correlation_before)}")
print(f"After filtering:  {correlation_description(correlation_after)}")
print("\nCorrelation shows association, not causation; other variables, reverse "
      "causality, or chance may explain the relationship.")

results.to_csv(OUTPUT_PATH, index=False)
print(f"\nResults saved to {OUTPUT_PATH}")
