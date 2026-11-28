import pandas as pd
import sqlite3

# Load the CSV file and keep the literal "None" values in the holiday column.
data = pd.read_csv(
	"data/Metro_Interstate_Traffic_Volume (1).csv",
	keep_default_na=False,
)

# Create a SQLite database and connect to it.
connection = sqlite3.connect("data/traffic.db")

# Import the dataset into a table named traffic.
data.to_sql("traffic", connection, if_exists="replace", index=False)

# Count the rows in the table to verify that the import worked.
record_count = connection.execute("SELECT COUNT(*) FROM traffic").fetchone()[0]
print(f"Total records: {record_count}")

# Display the first five records.
first_five = pd.read_sql_query("SELECT * FROM traffic LIMIT 5", connection)
print(first_five)

# Close the database connection.
connection.close()
