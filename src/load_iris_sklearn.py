# =============================================================================
# FILE: load_iris_sklearn.py
# PURPOSE: Load the Iris dataset using Scikit-learn's built-in loader,
#          understand its structure, and convert it to a Pandas DataFrame.
# =============================================================================

# -----------------------------------------------------------------------------
# LINE 1: Import the dataset loader from scikit-learn
# -----------------------------------------------------------------------------
# scikit-learn (sklearn) comes with several classic datasets built-in.
# 'datasets' is a module inside sklearn that contains loaders for these.
# 'load_iris' is a FUNCTION inside that module.
# We import ONLY what we need — this is a Python best practice.

from sklearn import datasets

# -----------------------------------------------------------------------------
# LINE 2: Import Pandas
# -----------------------------------------------------------------------------
# pandas is the most popular Python library for working with tabular data.
# 'pd' is the standard alias (short name) everyone uses for pandas.
# An alias lets us type 'pd.DataFrame()' instead of 'pandas.DataFrame()'.

import pandas as pd

# =============================================================================
# STEP 1: LOAD THE DATASET
# =============================================================================

# -----------------------------------------------------------------------------
# LINE 3: Call load_iris() to load the dataset
# -----------------------------------------------------------------------------
# load_iris() is a function provided by scikit-learn.
# It returns a special object called a "Bunch" — think of it like a dictionary
# with named keys you can access using dot notation (iris.data, iris.target, etc.)
#
# It does NOT read from a CSV file.
# The data is stored INSIDE scikit-learn's package itself.
# That means no internet connection or file download is needed.

iris_bunch = datasets.load_iris()

# iris_bunch is now a Bunch object containing:
#   .data         -> the feature measurements (2D array of numbers)
#   .target       -> the class labels (1D array of 0s, 1s, 2s)
#   .target_names -> the species names ['setosa', 'versicolor', 'virginica']
#   .feature_names -> the column names ['sepal length (cm)', ...]
#   .DESCR        -> a full text description of the dataset

# -----------------------------------------------------------------------------
# LINE 4: Print the keys of the Bunch object
# -----------------------------------------------------------------------------
# .keys() shows us all the attributes available in the Bunch object.
# This is useful for exploration when you first receive a new dataset.

print("=" * 60)
print("KEYS AVAILABLE IN THE IRIS BUNCH OBJECT")
print("=" * 60)
print(list(iris_bunch.keys()))
# Expected output: ['data', 'target', 'frame', 'target_names',
#                   'DESCR', 'feature_names', 'filename', 'data_module']


# =============================================================================
# STEP 2: UNDERSTAND THE RAW DATA
# =============================================================================

# -----------------------------------------------------------------------------
# WHAT ARE FEATURES?
# -----------------------------------------------------------------------------
# Features (also called: inputs, predictors, independent variables, X)
# are the MEASUREMENTS we use to make a prediction.
# In the Iris dataset, there are 4 features per flower:
#   1. sepal length (cm)
#   2. sepal width  (cm)
#   3. petal length (cm)
#   4. petal width  (cm)
#
# Visually:
#   Sepal = the outer, leaf-like parts that protect the flower bud
#   Petal = the colorful inner parts of the flower
#
# The model LEARNS from these feature values to recognize species.

print("\n" + "=" * 60)
print("FEATURE NAMES (Column Names)")
print("=" * 60)
print(iris_bunch.feature_names)
# Output: ['sepal length (cm)', 'sepal width (cm)',
#          'petal length (cm)', 'petal width (cm)']

# -----------------------------------------------------------------------------
# WHAT IS THE TARGET?
# -----------------------------------------------------------------------------
# The target (also called: label, output, dependent variable, y)
# is what we want to PREDICT.
# In the Iris dataset, the target is the SPECIES of the flower.
#
# Scikit-learn encodes species as integers:
#   0 = Iris setosa
#   1 = Iris versicolor
#   2 = Iris virginica
#
# The target_names array maps each number back to the species name.

print("\n" + "=" * 60)
print("TARGET NAMES (What each number means)")
print("=" * 60)
print(iris_bunch.target_names)
# Output: ['setosa' 'versicolor' 'virginica']

# -----------------------------------------------------------------------------
# LINE 5: Look at the raw feature data (numpy array)
# -----------------------------------------------------------------------------
# iris_bunch.data is a 2D NumPy array.
# Shape: (150, 4) means 150 rows (flowers) and 4 columns (features).

print("\n" + "=" * 60)
print("RAW FEATURE DATA (iris_bunch.data) - First 5 rows")
print("=" * 60)
print(iris_bunch.data[:5])
# [:5] means "take rows from index 0 to 4" (Python slicing — end is exclusive)
# So rows 0, 1, 2, 3, 4 are shown (the first 5 flowers)

print("\nShape of feature data:", iris_bunch.data.shape)
# .shape gives (rows, columns) -> (150, 4)

# -----------------------------------------------------------------------------
# LINE 6: Look at the raw target labels (numpy array)
# -----------------------------------------------------------------------------
# iris_bunch.target is a 1D NumPy array of integers (0, 1, or 2).
# Shape: (150,) means 150 values — one label per flower.

print("\n" + "=" * 60)
print("RAW TARGET LABELS (iris_bunch.target) - First 10 values")
print("=" * 60)
print(iris_bunch.target[:10])
# The first 10 are all 0 = Iris setosa

print("\nUnique class codes in target:", set(iris_bunch.target))
# set() removes duplicates, showing only {0, 1, 2}

print("Shape of target data:", iris_bunch.target.shape)
# .shape gives (150,) — one label per sample


# =============================================================================
# STEP 3: CONVERT TO A PANDAS DATAFRAME
# =============================================================================
# A NumPy array is just numbers — no column names, no labels.
# A Pandas DataFrame is like a spreadsheet — it has named columns,
# row indices, and many useful methods for data analysis.
#
# We combine:
#   - iris_bunch.data         -> the raw numeric measurements
#   - iris_bunch.feature_names -> the column names for those measurements

# -----------------------------------------------------------------------------
# LINE 7: Create a DataFrame from the feature array
# -----------------------------------------------------------------------------
# pd.DataFrame() creates a table from raw data.
# Arguments:
#   data    -> the 2D array of numbers (150 rows x 4 columns)
#   columns -> a list of column names to label each column

features_df = pd.DataFrame(
    data=iris_bunch.data,           # The 150x4 NumPy array of measurements
    columns=iris_bunch.feature_names  # ['sepal length (cm)', 'sepal width (cm)',
                                      #  'petal length (cm)', 'petal width (cm)']
)

# At this point, features_df has 150 rows and 4 columns,
# but NO species column yet.

# -----------------------------------------------------------------------------
# LINE 8: Add the target column (species) to the DataFrame
# -----------------------------------------------------------------------------
# We add a new column called 'species' to features_df.
# In pandas, df['new_column'] = values adds a new column on the right.
#
# iris_bunch.target          -> gives us [0, 0, 0, ..., 1, 1, ..., 2, 2, ...]
# iris_bunch.target_names[x] -> maps 0->'setosa', 1->'versicolor', 2->'virginica'
#
# We use a LIST COMPREHENSION to convert every number to its species name:
# [iris_bunch.target_names[code] for code in iris_bunch.target]
#   -> for each number (code) in the target array,
#      look up the name at that index in target_names

features_df['species'] = [
    iris_bunch.target_names[species_code]   # Look up the species name by its code
    for species_code                         # For each code in the target array
    in iris_bunch.target                     # (0s, 1s, and 2s)
]

# Now features_df has 5 columns:
#   sepal length (cm) | sepal width (cm) | petal length (cm) | petal width (cm) | species

# Give the DataFrame a cleaner name to reflect its full content
iris_df = features_df   # Rename for clarity

# =============================================================================
# STEP 4: EXPLORE THE DATAFRAME
# =============================================================================

# -----------------------------------------------------------------------------
# LINE 9: Display the first 5 rows
# -----------------------------------------------------------------------------
# .head() returns the first N rows of a DataFrame (default N=5).
# This is the standard way to quickly peek at your data after loading it.

print("\n" + "=" * 60)
print("FIRST 5 ROWS OF THE IRIS DATAFRAME")
print("=" * 60)
print(iris_df.head())
# Output: A table showing rows 0-4 with all 5 columns

# -----------------------------------------------------------------------------
# LINE 10: Check the shape
# -----------------------------------------------------------------------------
# .shape gives (number_of_rows, number_of_columns)
# We expect (150, 5): 150 flowers, 5 columns (4 features + species)

print("\n" + "=" * 60)
print("DATAFRAME SHAPE")
print("=" * 60)
number_of_rows, number_of_columns = iris_df.shape
print(f"  Rows    : {number_of_rows}  (one row per flower sample)")
print(f"  Columns : {number_of_columns}  (4 feature measurements + 1 species label)")

# -----------------------------------------------------------------------------
# LINE 11: Check column names and data types
# -----------------------------------------------------------------------------
# .dtypes shows the data type of each column:
#   float64 -> decimal numbers (our 4 measurement columns)
#   object  -> text/string (our species column)

print("\n" + "=" * 60)
print("COLUMN NAMES AND DATA TYPES")
print("=" * 60)
print(iris_df.dtypes)

# -----------------------------------------------------------------------------
# LINE 12: Count how many of each species there are
# -----------------------------------------------------------------------------
# .value_counts() on a column counts how many times each unique value appears.
# For a balanced dataset, each species should have the same count (50 each).

print("\n" + "=" * 60)
print("SPECIES COUNT (How many flowers per class)")
print("=" * 60)
species_count = iris_df['species'].value_counts()
print(species_count)

# -----------------------------------------------------------------------------
# LINE 13: View the last 5 rows (optional but good practice)
# -----------------------------------------------------------------------------
# .tail() returns the last N rows (default N=5).
# Useful to confirm all 150 rows were loaded (not just the beginning).

print("\n" + "=" * 60)
print("LAST 5 ROWS OF THE IRIS DATAFRAME")
print("=" * 60)
print(iris_df.tail())

# -----------------------------------------------------------------------------
# BONUS: Full dataset description from scikit-learn
# -----------------------------------------------------------------------------
# iris_bunch.DESCR contains a detailed text description of the dataset.
# Uncomment the lines below to read it:

# print("\n" + "=" * 60)
# print("DATASET DESCRIPTION")
# print("=" * 60)
# print(iris_bunch.DESCR)

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Dataset source   : sklearn.datasets.load_iris() [built-in]")
print(f"  Total samples    : {number_of_rows} flowers")
print(f"  Feature columns  : {iris_bunch.feature_names}")
print(f"  Target column    : 'species' -> {list(iris_bunch.target_names)}")
print(f"  Data type        : Pandas DataFrame")
print()
print("  Features (X) = what we MEASURE -> 4 numeric columns")
print("  Target   (y) = what we PREDICT -> 1 text column (species name)")
print()
print("[OK] Dataset loaded successfully! Ready to explore further.")
print("     NOTE: We are NOT preprocessing yet.")
