# =============================================================================
# FILE: 01_load_data.py
# STEP 1: Load and Inspect the Iris Dataset
# =============================================================================
# PURPOSE:
#   - Load the iris.csv file from the data/ folder
#   - Inspect its shape, columns, data types, and first few rows
#   - Check for missing values so we know if cleaning is needed
# =============================================================================

import pandas as pd  # pandas is used to read and work with tabular data (CSV files)

# -----------------------------------------------------------------------------
# STEP 1.1: Load the Dataset
# -----------------------------------------------------------------------------
# pd.read_csv() reads a CSV file and converts it into a DataFrame (table).
# A DataFrame is like an Excel sheet ? rows and columns.
# We store it in a variable called 'df' (short for DataFrame).

df = pd.read_csv("data/iris.csv")  # Reads iris.csv from the data/ folder

# -----------------------------------------------------------------------------
# STEP 1.2: View the First 5 Rows
# -----------------------------------------------------------------------------
# df.head() returns the first 5 rows of the dataset by default.
# This lets us see the column names and sample data at a glance.

print("=" * 60)
print("FIRST 5 ROWS OF THE DATASET")
print("=" * 60)
print(df.head())

# -----------------------------------------------------------------------------
# STEP 1.3: View the Last 5 Rows
# -----------------------------------------------------------------------------
# df.tail() shows the last 5 rows ? useful to confirm all rows were loaded.

print("\n" + "=" * 60)
print("LAST 5 ROWS OF THE DATASET")
print("=" * 60)
print(df.tail())

# -----------------------------------------------------------------------------
# STEP 1.4: Dataset Shape
# -----------------------------------------------------------------------------
# df.shape returns a tuple (rows, columns).
# For iris: (150, 6) means 150 flowers and 6 columns.

number_of_rows, number_of_columns = df.shape  # Unpack the tuple into two variables
print("\n" + "=" * 60)
print(f"DATASET SHAPE: {number_of_rows} rows x {number_of_columns} columns")
print("=" * 60)

# -----------------------------------------------------------------------------
# STEP 1.5: Column Names
# -----------------------------------------------------------------------------
# df.columns returns the list of all column names in the dataset.

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)
print(list(df.columns))  # Convert to list for cleaner display

# -----------------------------------------------------------------------------
# STEP 1.6: Data Types of Each Column
# -----------------------------------------------------------------------------
# df.dtypes tells us what type of data each column holds:
#   - float64 -> decimal numbers (our feature columns)
#   - object  -> text/string (our target column: species)

print("\n" + "=" * 60)
print("DATA TYPES OF EACH COLUMN")
print("=" * 60)
print(df.dtypes)

# -----------------------------------------------------------------------------
# STEP 1.7: Dataset Info (Summary)
# -----------------------------------------------------------------------------
# df.info() gives a full summary:
#   - Number of rows, columns
#   - Data type of each column
#   - Non-null count (helps find missing values)

print("\n" + "=" * 60)
print("DATASET INFO")
print("=" * 60)
df.info()

# -----------------------------------------------------------------------------
# STEP 1.8: Check for Missing Values
# -----------------------------------------------------------------------------
# df.isnull() returns True/False for each cell (True = missing value).
# .sum() counts the number of True values per column.
# If all values are 0, the dataset is clean (no missing data).

print("\n" + "=" * 60)
print("MISSING VALUES PER COLUMN")
print("=" * 60)
missing_values = df.isnull().sum()  # Count nulls per column
print(missing_values)

# Check if the dataset has any missing values at all
total_missing = missing_values.sum()  # Total across all columns
if total_missing == 0:
    print("\n[OK] No missing values found! The dataset is clean.")
else:
    print(f"\n[WARN]  Found {total_missing} missing values. Cleaning needed.")

# -----------------------------------------------------------------------------
# STEP 1.9: Count of Each Species (Class Distribution)
# -----------------------------------------------------------------------------
# df['species'].value_counts() counts how many flowers belong to each class.
# For a balanced dataset, all 3 classes should have equal counts (50 each).

print("\n" + "=" * 60)
print("SPECIES / CLASS DISTRIBUTION")
print("=" * 60)
species_counts = df['species'].value_counts()
print(species_counts)

print("\n[OK] Step 1 Complete: Data loaded and inspected successfully!")
print("   -> Next: Run 02_eda.py for Exploratory Data Analysis")
