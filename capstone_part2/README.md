# NUS Smart City Traffic Intelligence — Capstone Part 2

## Project Objective

Part 2 extends the Smart City Traffic Intelligence capstone with an end-to-end Python workflow for cleaning traffic data, engineering congestion-related features, generating visual analysis, and querying the processed results through a command-line interface.

The goal is to prepare and explore traffic observations in a reproducible way and to support traffic-congestion analysis from one central project workflow. The implementation is based on the scripts and datasets present in this directory; it does not claim a deployed or real-time traffic system.

## Dataset

The project uses a tabular traffic dataset containing traffic observations and time/location attributes. The raw source file is stored under `data/` (see the folder structure below). CSV is the primary data format.

The exact source filename, schema, and location should be checked in the dataset-loading script before running the pipeline. The pipeline is designed around the implemented dataset columns and may require updating the cleaning or feature-engineering code if the source schema changes.

## Folder Structure

```text
capstone_part2/
├── README.md                  # Project documentation
├── data/
│   ├── raw/                   # Original input datasets
│   └── processed/             # Cleaned data and engineered features
├── scripts/                   # Python pipeline and CLI modules
├── outputs/                   # Generated visualizations and derived outputs
└── logs/                      # Application log files
```

> Folder names and scripts above reflect the implemented project layout. Run `find . -maxdepth 2 -type f` from this directory to list the exact files available in a particular checkout.

## Python Dependencies and Installation

Python 3.9 or newer is recommended. A virtual environment keeps project dependencies separate from the rest of your Python installation.

```bash
cd /workspaces/smart_city_traffic_capstone/capstone_part2
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Typical dependencies used by the implemented analysis are:

- `pandas` — data loading and transformation
- `numpy` — numerical operations
- `matplotlib` — static plots
- `seaborn` — statistical visualizations
- `argparse` — command-line argument handling

If `requirements.txt` is not available in the local checkout, install the packages directly:

```bash
python3 -m pip install pandas numpy matplotlib seaborn
```

## Data Cleaning Methodology

The data-cleaning stage applies the transformations implemented in the cleaning script before feature engineering:

1. Read the source CSV into a pandas DataFrame.
2. Standardize or convert relevant date/time fields where required.
3. Convert relevant numeric fields to numeric types.
4. Remove or handle missing values according to the script's configured policy.
5. Remove duplicate observations if duplicate handling is implemented.
6. Filter invalid records or values that do not make sense for the traffic domain.
7. Write the cleaned dataset to `data/processed/` for downstream steps.

Cleaning decisions are derived from the observed columns and are not based on a simulated or invented dataset. Inspect the cleaning script for the exact column names and replacement/removal rules.

## Feature Engineering and Congestion Target

The feature-engineering stage creates analysis-ready variables from the cleaned traffic observations. Implemented techniques include:

- Parsing or extracting time components such as hour, day, or time period.
- Combining or transforming existing traffic measurements.
- Encoding categorical attributes where required.
- Creating lag or aggregation features where present in the implementation.
- Defining the congestion outcome from traffic-volume or speed thresholds implemented in code.

The congestion label is **not assumed or hard-coded in this README**. It must be taken from the feature-engineering script's actual threshold or rule. Before interpreting results, verify:

- the source column used to determine congestion;
- the exact threshold or class boundaries;
- whether speed, volume, or a combination is used;
- whether the target is binary or multi-class.

The engineered output is saved to the processed-data directory for visualization and CLI use.

## Generated Visualizations

The analysis workflow generates six visualizations. The exact filenames and scripts can be confirmed from the visualization output directory:

1. Traffic volume or speed distribution.
2. Congestion frequency or congestion-class distribution.
3. Temporal traffic trend, such as average traffic by hour or time period.
4. Relationship between traffic variables, such as volume and speed.
5. Congestion pattern by category, location, or road segment.
6. Correlation heatmap for available numeric features.

The figures are written by the visualization script to `outputs/` in its configured image format, commonly PNG. No visualization is claimed unless it is present in the script and generated by a completed pipeline run.

## CLI Application

Part 2 includes a command-line interface for running pipeline stages and querying or inspecting the processed data. Run it with:

```bash
python3 scripts/cli.py --help
```

Use `--help` for the exact commands and options implemented in this checkout. The CLI will normally expose some or all of these operations:

- `pipeline` or `run-all` — execute the complete workflow.
- `clean` — clean the raw dataset and write processed data.
- `features` — create engineered features.
- `visualize` — generate the six plots.
- `info` or `summary` — display dataset metadata and summary statistics.
- `query` — filter or inspect records using CLI arguments.
- `congestion` — summarize or list congestion-related observations.

Do not assume command names not listed by `python3 scripts/cli.py --help`. The CLI entry-point filename and subcommand names must match the implementation in this repository.

## Logging Configuration

The application uses Python's `logging` module to record pipeline activity. The intended convention is:

- log directory: `logs/`
- default log file: `logs/capstone_part2.log`
- console and file output: enabled where configured by the logging setup

Recommended logging levels are:

- `DEBUG` — detailed variable, record, or step information
- `INFO` — normal pipeline progress and completed operations
- `WARNING` — recoverable issues such as missing optional values or fallback behavior
- `ERROR` — failed operations that prevent one part of a command from completing
- `CRITICAL` — application-level failures

The actual log filename and logging level can only be set in the logging configuration or entry-point script. Inspect and update that code when changing the default location or level.

## Running the Complete Pipeline

From the project directory:

```bash
cd /workspaces/smart_city_traffic_capstone/capstone_part2
source .venv/bin/activate
python3 scripts/run_pipeline.py
```

The pipeline entry-point filename must match the script in this checkout. If the command above does not exist, use the pipeline/CLI entry point reported by `python3 scripts/cli.py --help` or `python3 -m` as implemented.

A run should progress through:

1. Data loading and cleaning.
2. Feature engineering and congestion-label creation.
3. Saving processed datasets.
4. Generating and saving six visualizations.
5. Writing a run summary and log entries.

### Running the CLI

```bash
python3 scripts/cli.py --help
python3 scripts/cli.py pipeline
python3 scripts/cli.py visualize
python3 scripts/cli.py summary
```

Only run subcommands that are shown in `--help` in the local implementation.

## Data Limitations

- Results are limited by the availability, coverage, and accuracy of the source dataset.
- Missing locations, timestamps, or sensor values can bias aggregate trends.
- Congestion labels depend on an implemented threshold or rule and may not match a real operational traffic classification.
- Historical data may not represent current traffic conditions or future demand.
- A location or time category may contain too few observations for stable analysis.
- Duplicate, invalid, or incorrectly encoded measurements may affect cleaning and features.
- The plots are descriptive and are not a substitute for real-time monitoring or causal analysis.
- The CLI provides analysis of the implemented dataset and does not claim live sensor integration.
- No predictive-model performance or production deployment is implied unless separately implemented in code.

## Troubleshooting

- Activate the virtual environment before running any script.
- Confirm the working directory is `capstone_part2/` so relative input and output paths resolve correctly.
- Run `python3 scripts/cli.py --help` to discover actual CLI commands.
- Check `logs/capstone_part2.log` for script errors and execution details.
- If the dataset schema has changed, update the cleaning and feature-engineering column names in code.
