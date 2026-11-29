"""Run the Smart City Traffic Intelligence processing stages in order."""

import logging
import subprocess
import sys
from pathlib import Path


LOGGER = logging.getLogger(__name__)


def configure_logging():
	"""Configure consistent logging to the console and pipeline.log."""
	formatter = logging.Formatter(
		"%(asctime)s %(levelname)s %(name)s: %(message)s"
	)
	LOGGER.setLevel(logging.INFO)
	LOGGER.handlers.clear()

	console_handler = logging.StreamHandler()
	console_handler.setFormatter(formatter)
	log_file = Path(__file__).resolve().parent / "pipeline.log"
	file_handler = logging.FileHandler(log_file, encoding="utf-8")
	file_handler.setFormatter(formatter)
	LOGGER.addHandler(console_handler)
	LOGGER.addHandler(file_handler)
	LOGGER.propagate = False



def run_pipeline():
	"""Run the three project scripts sequentially."""
	project_directory = Path(__file__).resolve().parent
	stages = (
		("Stage 1/3: loading and cleaning the original CSV dataset", "data_pipeline.py"),
		("Stage 2/3: generating engineered features and congestion targets", "feature_engineering.py"),
		("Stage 3/3: generating all six visualizations", "visualizations.py"),
	)

	for start_message, script_name in stages:
		LOGGER.info(start_message)
		script_path = project_directory / script_name
		try:
			subprocess.run(
				[sys.executable, str(script_path)],
				cwd=project_directory,
				check=True,
			)
		except subprocess.CalledProcessError as error:
			LOGGER.error("%s failed with exit code %d", script_name, error.returncode)
			raise
		except OSError as error:
			LOGGER.error("Could not execute %s: %s", script_name, error)
			raise

		LOGGER.info("%s completed successfully", script_name)


def main():
	configure_logging()
	try:
		run_pipeline()
	except (subprocess.CalledProcessError, OSError):
		LOGGER.error("Pipeline failed; stopping execution")
		return 1

	LOGGER.info("All pipeline stages completed successfully")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
