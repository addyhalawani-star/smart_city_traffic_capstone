"""Interactive command-line application for exploring processed traffic data."""

import logging
from pathlib import Path

import pandas as pd


DATA_FILE = Path(__file__).resolve().parent / "processed_traffic.csv"
LOGGER = logging.getLogger(__name__)


def configure_logging() -> None:
	"""Configure console and append-only file logging for the application."""
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s %(levelname)s %(name)s %(message)s",
		handlers=[
			logging.StreamHandler(),
			logging.FileHandler(DATA_FILE.parent / "pipeline.log", mode="a", encoding="utf-8"),
		],
	)


def load_data() -> pd.DataFrame:
	"""Load the processed traffic dataset from the application directory."""
	try:
		data = pd.read_csv(DATA_FILE)
	except FileNotFoundError as error:
		raise FileNotFoundError(f"Dataset not found: {DATA_FILE}") from error
	except pd.errors.EmptyDataError as error:
		raise ValueError("The dataset is empty.") from error
	except pd.errors.ParserError as error:
		raise ValueError("The dataset could not be read as a CSV file.") from error

	required_columns = {"traffic_volume", "hour", "weather_main", "is_weekend"}
	missing_columns = required_columns.difference(data.columns)
	if missing_columns:
		missing = ", ".join(sorted(missing_columns))
		raise ValueError(f"The dataset is missing required columns: {missing}")
	return data


def display_summary(data: pd.DataFrame) -> None:
	"""Display the dataset dimensions and descriptive traffic statistics."""
	print(f"\nRows: {len(data)}")
	print(f"Columns: {len(data.columns)}")
	print("\nDescriptive statistics for traffic_volume:")
	print(data["traffic_volume"].describe().to_string())


def display_busiest_hours(data: pd.DataFrame) -> None:
	"""Display the five hours with the highest average traffic volume."""
	busiest = (
		data.groupby("hour", dropna=False)["traffic_volume"]
		.mean()
		.sort_values(ascending=False)
		.head(5)
	)
	print("\nFive busiest hours by average traffic volume:")
	print(busiest.to_string(float_format="{:.2f}".format))


def analyse_weather(data: pd.DataFrame) -> None:
	"""Display average traffic volume for each main weather condition."""
	averages = data.groupby("weather_main")["traffic_volume"].mean().sort_values(
		ascending=False
	)
	print("\nAverage traffic volume by weather_main:")
	print(averages.to_string(float_format="{:.2f}".format))


def compare_weekdays_and_weekends(data: pd.DataFrame) -> None:
	"""Display average traffic volume for weekdays and weekends."""
	averages = data.groupby("is_weekend")["traffic_volume"].mean()
	print("\nAverage traffic volume by is_weekend:")
	for is_weekend, average in averages.items():
		label = "Weekend" if bool(is_weekend) else "Weekday"
		print(f"{label}: {average:.2f}")


def display_hour_statistics(data: pd.DataFrame) -> None:
	"""Prompt for an hour and display statistics for matching records."""
	while True:
		try:
			hour_input = input("\nEnter an hour between 0 and 23: ")
			LOGGER.info("User supplied hour: %s", hour_input)
			hour = int(hour_input)
			if 0 <= hour <= 23:
				break
			LOGGER.error("Invalid hour input: %s", hour_input)
			print("Please enter a whole number from 0 to 23.")
		except ValueError:
			LOGGER.error("Invalid hour input: %s", hour_input)
			print("Invalid input. Please enter a whole number from 0 to 23.")

	matching_rows = data[data["hour"] == hour]
	if matching_rows.empty:
		print(f"No records were found for hour {hour}.")
		return

	print(f"\nTraffic statistics for hour {hour}:")
	print(matching_rows["traffic_volume"].describe().to_string())


def display_menu() -> None:
	"""Print the available application options."""
	print("\nSmart City Traffic Intelligence")
	print("1. Display dataset summary")
	print("2. Display the five busiest hours")
	print("3. Analyse traffic by weather")
	print("4. Compare weekday and weekend traffic")
	print("5. Display statistics for an hour")
	print("6. Exit")


def main() -> None:
	"""Run the interactive traffic analysis application."""
	try:
		data = load_data()
	except (FileNotFoundError, ValueError) as error:
		print(f"Error loading dataset: {error}")
		return

	while True:
		display_menu()
		choice = input("Choose an option (1-6): ").strip()
		LOGGER.info("User selected menu option: %s", choice)

		if choice == "1":
			display_summary(data)
		elif choice == "2":
			display_busiest_hours(data)
		elif choice == "3":
			analyse_weather(data)
		elif choice == "4":
			compare_weekdays_and_weekends(data)
		elif choice == "5":
			display_hour_statistics(data)
		elif choice == "6":
			print("Goodbye!")
			break
		else:
			LOGGER.error("Invalid menu choice: %s", choice)
			print("Invalid choice. Please select an option from 1 to 6.")


if __name__ == "__main__":
	configure_logging()
	main()
