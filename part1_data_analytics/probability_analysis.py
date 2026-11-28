"""Calculate traffic-event probabilities and save the results as CSV."""

import math
import sqlite3
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = SCRIPT_DIR.parent / "data" / "traffic.db"
RESULTS_PATH = SCRIPT_DIR / "probability_results.csv"


def ratio(numerator, denominator):
	"""Return NaN instead of raising an error for a zero denominator."""
	return numerator / denominator if denominator else math.nan


def main():
	with sqlite3.connect(DATABASE_PATH) as connection:
		traffic = pd.read_sql_query(
			"SELECT temp, traffic_volume, weather_main FROM traffic", connection
		)

	temperature = pd.to_numeric(traffic["temp"], errors="coerce")
	volume = pd.to_numeric(traffic["traffic_volume"], errors="coerce")
	congestion = volume.gt(5500).fillna(False)
	clear = traffic["weather_main"].eq("Clear").fillna(False)
	clouds = traffic["weather_main"].eq("Clouds").fillna(False)

	total = len(traffic)
	congestion_count = int(congestion.sum())
	clear_count = int(clear.sum())
	joint_count = int((congestion & clear).sum())
	p_congestion = ratio(congestion_count, total)
	p_clear = ratio(clear_count, total)
	p_joint = ratio(joint_count, total)
	p_clear_given_congestion = ratio(joint_count, congestion_count)

	# Zero-Kelvin and missing/non-numeric temperatures are not eligible.
	valid_temp = temperature.notna() & temperature.ne(0)
	eligible_congested = congestion & valid_temp
	eligible_count = int(eligible_congested.sum())
	high_temp_count = int((eligible_congested & temperature.gt(292)).sum())
	p_high_temp_given_congestion = ratio(high_temp_count, eligible_count)

	product = p_congestion * p_clear
	difference = p_joint - product
	if math.isnan(difference):
		independence_interpretation = "Cannot assess independence: no observations."
	elif math.isclose(p_joint, product, rel_tol=1e-9, abs_tol=1e-12):
		independence_interpretation = "Joint probability matches the product; consistent with independence."
	else:
		independence_interpretation = "Joint probability differs from the product; the events show evidence of dependence."

	# 2x2 table: rows are Clear/Clouds; columns are congestion/no congestion.
	clear_congested = int((clear & congestion).sum())
	clear_not_congested = int((clear & ~congestion).sum())
	clouds_congested = int((clouds & congestion).sum())
	clouds_not_congested = int((clouds & ~congestion).sum())
	odds_denominator = clear_not_congested * clouds_congested
	odds_numerator = clear_congested * clouds_not_congested
	if odds_denominator:
		odds_ratio = odds_numerator / odds_denominator
	elif odds_numerator:
		odds_ratio = math.inf
	else:
		odds_ratio = math.nan

	if math.isnan(odds_ratio):
		odds_interpretation = "Undefined because the contingency table does not provide informative odds."
	elif math.isinf(odds_ratio):
		odds_interpretation = "Estimated congestion odds are higher in Clear weather (infinite odds ratio)."
	elif odds_ratio > 1:
		odds_interpretation = "Congestion odds are higher in Clear than in Clouds."
	elif odds_ratio < 1:
		odds_interpretation = "Congestion odds are lower in Clear than in Clouds."
	else:
		odds_interpretation = "Congestion odds are equal in Clear and Clouds."

	rows = [
		("P(Congestion)", p_congestion, f"{congestion_count} of {total} rows are congested."),
		("P(Clear Weather)", p_clear, f"{clear_count} of {total} rows have Clear weather."),
		("P(Congestion AND Clear Weather)", p_joint, f"{joint_count} of {total} rows meet both conditions."),
		("P(Clear Weather | Congestion)", p_clear_given_congestion, "Fraction of congested rows with Clear weather."),
		("P(High Temperature | Congestion)", p_high_temp_given_congestion, f"{high_temp_count} of {eligible_count} congested rows with valid nonzero temperatures exceed 292 K."),
		("Product of individual probabilities", product, "P(Congestion) multiplied by P(Clear Weather)."),
		("Joint probability minus product", difference, independence_interpretation),
		("Odds ratio (Clear vs Clouds)", odds_ratio, odds_interpretation),
		("Clear: congestion", clear_congested, "2x2 contingency table count."),
		("Clear: no congestion", clear_not_congested, "2x2 contingency table count."),
		("Clouds: congestion", clouds_congested, "2x2 contingency table count."),
		("Clouds: no congestion", clouds_not_congested, "2x2 contingency table count."),
	]
	results = pd.DataFrame(rows, columns=["Metric", "Value", "Interpretation"])
	results.to_csv(RESULTS_PATH, index=False)

	print(f"Analyzed {total} rows from {DATABASE_PATH}.")
	for metric, value, interpretation in rows:
		shown = f"{value:.6g}" if pd.notna(value) else "undefined (zero denominator)"
		print(f"{metric}: {shown} — {interpretation}")
	print(f"Results saved to {RESULTS_PATH}.")


if __name__ == "__main__":
	main()
