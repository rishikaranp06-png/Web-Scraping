# =============================================================================
# FILE: eda_iris.py
# PURPOSE: Exploratory Data Analysis (EDA) on the Iris Dataset
# =============================================================================
# EDA is always the SECOND step in any ML project (after loading data).
# It means: deeply understanding your data BEFORE building any model.
#
# WHY DO EDA?
#   - Find missing values before they break your model
#   - Understand the range and spread of each feature
#   - Spot which features best separate the classes
#   - Detect outliers or unusual patterns
#   - Decide which preprocessing steps are needed
# =============================================================================

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------

from sklearn import datasets       # To load the built-in Iris dataset

import pandas as pd                # For DataFrame manipulation and display
import numpy as np                 # For numerical calculations

import matplotlib                  # The base library for plotting
matplotlib.use("Agg")              # Use non-interactive backend (saves to file, no popup)
import matplotlib.pyplot as plt    # pyplot is the interface we use to build/save plots

import seaborn as sns              # High-level statistical visualization library
                                   # Seaborn is built ON TOP of matplotlib
                                   # It makes beautiful plots with fewer lines of code

import os                          # For creating output directories

# -----------------------------------------------------------------------------
# SETUP: Create folder to save all plots
# -----------------------------------------------------------------------------
# os.makedirs() creates the folder path if it doesn't already exist.
# exist_ok=True means: if the folder already exists, don't raise an error.

PLOTS_FOLDER = "outputs/eda_plots"
os.makedirs(PLOTS_FOLDER, exist_ok=True)

# -----------------------------------------------------------------------------
# HELPER FUNCTION: Save and close plot
# -----------------------------------------------------------------------------
# We define a reusable function so we don't repeat the same 3 lines
# (savefig + close + print) after every single plot.
#
# def   -> keyword to define a function
# path  -> the argument (file path where the plot is saved)

def save_plot(path):
    """Save the current matplotlib figure to disk and close it."""
    plt.savefig(path, dpi=150, bbox_inches='tight')
    # dpi=150        -> resolution: 150 dots per inch (clear, not too heavy)
    # bbox_inches    -> ensures nothing is cut off at the edges
    plt.close()    # Frees memory by closing the figure
    print(f"   [SAVED] {path}")


# =============================================================================
# STEP 1: LOAD THE DATASET
# =============================================================================
# We load using sklearn's built-in loader (no CSV file required).

iris_bunch = datasets.load_iris()

# Convert to a Pandas DataFrame with named columns
iris_df = pd.DataFrame(
    data=iris_bunch.data,
    columns=iris_bunch.feature_names
)

# Add a readable species name column (text, not numbers)
iris_df['species'] = [
    iris_bunch.target_names[code]
    for code in iris_bunch.target
]

# Also add a numeric target column (0, 1, 2) — useful for correlation later
iris_df['target'] = iris_bunch.target

# Define feature column names for reuse throughout the script
feature_columns = list(iris_bunch.feature_names)
# ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

# Define a consistent color palette for the 3 species
# Using a dictionary means: when we plot, setosa is always orange, etc.
SPECIES_PALETTE = {
    'setosa':     '#E74C3C',   # Red
    'versicolor': '#3498DB',   # Blue
    'virginica':  '#2ECC71'    # Green
}

print("=" * 65)
print("IRIS EDA — Exploratory Data Analysis")
print("=" * 65)
print(f"Dataset loaded: {iris_df.shape[0]} rows x {iris_df.shape[1]} columns")
print()


# =============================================================================
# EDA SECTION 1: BASIC STRUCTURE
# =============================================================================

# -----------------------------------------------------------------------------
# 1A: Dataset Shape
# -----------------------------------------------------------------------------
# .shape returns a tuple: (number_of_rows, number_of_columns)
# This is the very first thing to check — how big is the data?

print("=" * 65)
print("1A. DATASET SHAPE")
print("=" * 65)
rows, cols = iris_df.shape
print(f"  Shape     : {iris_df.shape}")
print(f"  Rows      : {rows}  (one row = one flower sample)")
print(f"  Columns   : {cols}  (4 features + species + target)")

# -----------------------------------------------------------------------------
# 1B: Column Names
# -----------------------------------------------------------------------------
# .columns returns the index of column names.
# We convert to list() for a cleaner display.

print("\n" + "=" * 65)
print("1B. COLUMN NAMES")
print("=" * 65)
for i, col in enumerate(iris_df.columns):
    # enumerate() gives us both the index (i) and the value (col)
    col_type = "Feature (input)" if col in feature_columns else "Label (output)"
    print(f"  [{i}] {col:<30} <- {col_type}")

# -----------------------------------------------------------------------------
# 1C: Data Types
# -----------------------------------------------------------------------------
# .dtypes tells us what kind of data each column holds.
# This matters because:
#   - ML models need NUMBERS — text columns must be encoded
#   - float64 = decimal numbers (our measurements)
#   - object  = text/string (our species column)
#   - int64   = integers (our numeric target column)

print("\n" + "=" * 65)
print("1C. DATA TYPES")
print("=" * 65)
print(iris_df.dtypes)
print()
print("  Explanation:")
print("  float64 -> Decimal numbers (our 4 measurement features)")
print("  object  -> Text/String    (the 'species' column)")
print("  int64   -> Integers       (the 'target' column: 0, 1, or 2)")

# -----------------------------------------------------------------------------
# 1D: Missing Values
# -----------------------------------------------------------------------------
# .isnull() returns True/False for every cell (True = the cell is empty/NaN)
# .sum()    counts the True values per column
# .sum()    again sums across all columns to get one total number
#
# WHY MISSING VALUES MATTER:
#   Most ML models cannot handle NaN (Not a Number) values.
#   If there are missing values, we must either:
#     a) Fill them in (imputation)
#     b) Drop the rows/columns

print("\n" + "=" * 65)
print("1D. MISSING VALUES")
print("=" * 65)
missing_per_column = iris_df.isnull().sum()
print(missing_per_column)

total_missing = missing_per_column.sum()
if total_missing == 0:
    print("\n  [OK] No missing values found! This dataset is perfectly clean.")
    print("       No imputation or cleaning is required.")
else:
    print(f"\n  [WARN] Found {total_missing} missing values across the dataset!")


# =============================================================================
# EDA SECTION 2: STATISTICAL SUMMARY
# =============================================================================

# -----------------------------------------------------------------------------
# 2A: Summary Statistics
# -----------------------------------------------------------------------------
# .describe() computes 8 statistical metrics for each NUMERIC column:
#
#   count  -> total non-null values (should be 150 for all)
#   mean   -> average value
#   std    -> standard deviation (how spread out values are from the mean)
#              small std = values are tightly clustered
#              large std = values are widely spread out
#   min    -> smallest value in the column
#   25%    -> 1st quartile: 25% of data falls BELOW this value
#   50%    -> median: the middle value (not affected by extreme outliers)
#   75%    -> 3rd quartile: 75% of data falls BELOW this value
#   max    -> largest value in the column

print("\n" + "=" * 65)
print("2A. SUMMARY STATISTICS (all numeric columns)")
print("=" * 65)
# We only include the 4 feature columns + target (not species text column)
print(iris_df[feature_columns].describe().round(2))
# .round(2) -> rounds all numbers to 2 decimal places for readability

print()
print("  Key observations from statistics:")
print("  - petal length has the LARGEST std (1.77) -> most variation")
print("  - sepal width  has the SMALLEST std (0.44) -> most consistent")
print("  - petal features are more DISCRIMINATIVE (bigger range)")

# -----------------------------------------------------------------------------
# 2B: Per-Species Statistics
# -----------------------------------------------------------------------------
# .groupby() splits the DataFrame into groups (one per species)
# .mean()    calculates the mean of each feature WITHIN each group
#
# WHY THIS MATTERS:
#   If one species has very different means from others,
#   that feature is a STRONG PREDICTOR for classification.

print("\n" + "=" * 65)
print("2B. MEAN FEATURE VALUES PER SPECIES")
print("=" * 65)
per_species_means = iris_df.groupby('species')[feature_columns].mean().round(2)
print(per_species_means)

print()
print("  Key observations:")
print("  - Setosa has MUCH smaller petal length (1.46cm) vs Virginica (5.55cm)")
print("  - Petal measurements STRONGLY separate setosa from the others")

# -----------------------------------------------------------------------------
# 2C: Class Distribution
# -----------------------------------------------------------------------------
# .value_counts() counts how many rows belong to each species.
# This tells us if the dataset is BALANCED or IMBALANCED.
#
# WHY BALANCE MATTERS:
#   If one class has 90% of samples, the model might just predict
#   that class every time and still be "90% accurate" — but useless!
#   The Iris dataset is perfectly balanced (50 of each) — ideal.

print("\n" + "=" * 65)
print("2C. CLASS DISTRIBUTION (samples per species)")
print("=" * 65)
class_distribution = iris_df['species'].value_counts()
print(class_distribution)
print()
for species, count in class_distribution.items():
    # items() gives (species_name, count) pairs
    percentage = (count / len(iris_df)) * 100
    bar = "#" * (count // 5)   # ASCII bar chart (each # = 5 samples)
    print(f"  {species:<12}: {bar} {count} ({percentage:.1f}%)")

print("\n  [OK] Dataset is PERFECTLY BALANCED: 50 flowers per species (33.3% each)")


# =============================================================================
# EDA SECTION 3: CORRELATION MATRIX
# =============================================================================

# -----------------------------------------------------------------------------
# 3A: Print Correlation Values
# -----------------------------------------------------------------------------
# .corr() computes the Pearson correlation between every pair of numeric columns.
# Pearson correlation ranges from -1.0 to +1.0:
#
#   +1.0 -> perfect POSITIVE correlation (both increase together)
#    0.0 -> NO correlation (completely unrelated)
#   -1.0 -> perfect NEGATIVE correlation (one goes up, other goes down)
#
# RULE OF THUMB:
#   |r| > 0.7  -> Strong correlation
#   |r| 0.4-0.7 -> Moderate correlation
#   |r| < 0.4  -> Weak correlation

print("\n" + "=" * 65)
print("3A. CORRELATION MATRIX (Pearson)")
print("=" * 65)
# Only compute correlation on numeric feature columns (not species text)
correlation_matrix = iris_df[feature_columns].corr()
print(correlation_matrix.round(2))

print()
print("  Key observations:")
print("  - petal length vs petal width  : r = 0.96 (very strong positive)")
print("  - petal length vs sepal length : r = 0.87 (strong positive)")
print("  - sepal width  vs petal length : r = -0.43 (moderate negative)")

# -----------------------------------------------------------------------------
# 3B: Visualize Correlation as a Heatmap
# -----------------------------------------------------------------------------
# A heatmap turns the correlation table into a color-coded grid:
#   - Dark red  -> strong POSITIVE correlation (+1.0)
#   - White     -> no correlation (0.0)
#   - Dark blue -> strong NEGATIVE correlation (-1.0)
#
# WHAT THIS TELLS US:
#   - Petal length and petal width are HIGHLY correlated -> they move together
#   - Highly correlated features can sometimes be redundant
#   - Sepal width is WEAKLY correlated with the others -> it's more independent

print("\n" + "=" * 65)
print("3B. GENERATING CORRELATION HEATMAP...")
print("=" * 65)

fig, ax = plt.subplots(figsize=(8, 6))
# fig -> the overall figure container
# ax  -> the axes (the actual plot area inside the figure)

# Shorten column names for display (remove "(cm)")
short_labels = ['Sepal\nLength', 'Sepal\nWidth', 'Petal\nLength', 'Petal\nWidth']

sns.heatmap(
    correlation_matrix,           # The 4x4 correlation table
    annot=True,                   # Show the correlation number inside each cell
    fmt=".2f",                    # Format: 2 decimal places
    cmap="RdYlGn",                # Color map: Red (negative) -> Yellow -> Green (positive)
    center=0,                     # Center the color scale at 0
    vmin=-1, vmax=1,              # Set exact range for color scale
    linewidths=0.8,               # Thin white lines between cells
    linecolor='white',
    xticklabels=short_labels,     # Custom x-axis labels
    yticklabels=short_labels,     # Custom y-axis labels
    ax=ax,
    annot_kws={"size": 12, "weight": "bold"}  # Make numbers bold and readable
)

ax.set_title(
    "Iris Dataset — Feature Correlation Matrix",
    fontsize=14, fontweight='bold', pad=15
)
plt.tight_layout()
save_plot(f"{PLOTS_FOLDER}/01_correlation_heatmap.png")


# =============================================================================
# EDA SECTION 4: PAIRPLOT
# =============================================================================

# -----------------------------------------------------------------------------
# What is a Pairplot?
# -----------------------------------------------------------------------------
# A pairplot draws a GRID of scatter plots:
#   - Every feature is plotted against every other feature
#   - The DIAGONAL shows the distribution of each feature (KDE curve)
#   - Each dot is colored by species
#
# A 4-feature dataset gives us a 4x4 grid = 16 subplots
# (12 scatter plots + 4 diagonal distribution curves)
#
# WHAT TO LOOK FOR:
#   - If dots of different colors are SEPARATED in a plot
#     -> that feature pair is GOOD for classification
#   - If dots are all MIXED together
#     -> that feature pair is NOT useful for separating classes
#
# KEY INSIGHT FROM IRIS PAIRPLOT:
#   - Setosa is completely separate in almost every plot (easy to classify)
#   - Versicolor and Virginica overlap slightly (harder to separate)
#   - Petal features show the CLEANEST separation between all 3 species

print("\n" + "=" * 65)
print("4.  GENERATING PAIRPLOT...")
print("=" * 65)
print("    (This may take a few seconds — it generates 16 subplots)")

# We create a version of the DataFrame with shorter column names for the plot
iris_plot_df = iris_df.copy()
# .copy() creates a full independent copy — changes here won't affect iris_df

iris_plot_df.columns = [
    'Sepal Length', 'Sepal Width',
    'Petal Length', 'Petal Width',
    'species', 'target'
]

pair_plot = sns.pairplot(
    iris_plot_df,
    hue='species',             # Color each point by species
    palette=SPECIES_PALETTE,   # Use our defined colors
    diag_kind='kde',           # Diagonal: KDE (smooth density curve)
                               # Alternative: 'hist' for histogram
    plot_kws={
        'alpha': 0.7,          # 70% opacity so overlapping dots are visible
        'edgecolor': 'white',  # White border around each dot
        'linewidth': 0.3
    },
    diag_kws={'alpha': 0.6},   # Slight transparency on diagonal curves
    height=2.2,                # Height of each individual subplot (in inches)
    corner=False               # Show the full square grid (not just lower half)
)

pair_plot.fig.suptitle(
    "Pairplot of All Iris Features by Species",
    y=1.02, fontsize=14, fontweight='bold'
)

save_plot(f"{PLOTS_FOLDER}/02_pairplot.png")
print("    What this tells us:")
print("    - SETOSA is completely isolated in petal-based plots")
print("    - VERSICOLOR and VIRGINICA overlap slightly (harder to classify)")
print("    - Petal Length vs Petal Width = the BEST pair for classification")


# =============================================================================
# EDA SECTION 5: HISTOGRAMS
# =============================================================================

# -----------------------------------------------------------------------------
# What is a Histogram?
# -----------------------------------------------------------------------------
# A histogram divides a feature's value range into "bins" (intervals).
# The HEIGHT of each bar = how many data points fall in that bin.
# It shows the DISTRIBUTION (shape) of a feature.
#
# WHAT DISTRIBUTION SHAPES TELL US:
#   - Bell curve (normal)  -> balanced, symmetric distribution
#   - Bimodal (two humps) -> likely two sub-groups in the data
#   - Skewed               -> more data on one side
#   - Uniform              -> spread evenly
#
# HERE: We overlay histograms for all 3 species on each feature.
# This shows HOW MUCH the species OVERLAP for each feature.
#   - If species histograms barely overlap -> strong separator
#   - If they overlap a lot               -> weak separator

print("\n" + "=" * 65)
print("5.  GENERATING HISTOGRAMS (one per feature, colored by species)...")
print("=" * 65)

# Create a 2x2 grid of subplots (one per feature)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
# plt.subplots(2, 2) -> 2 rows, 2 columns = 4 subplots total
# figsize=(13, 9)    -> total figure size in inches (width x height)
# axes               -> a 2D array of subplot objects

fig.suptitle(
    "Feature Distributions by Species (Histograms)",
    fontsize=16, fontweight='bold', y=1.01
)

# .flatten() converts the 2D array [[ax1,ax2],[ax3,ax4]] to [ax1,ax2,ax3,ax4]
# This lets us loop through subplots with a simple index
axes_flat = axes.flatten()

for idx, feature in enumerate(feature_columns):
    # enumerate() gives both the index (idx=0,1,2,3) and the feature name
    ax = axes_flat[idx]   # Select the correct subplot

    for species_name, color in SPECIES_PALETTE.items():
        # For each species, filter rows belonging to that species only
        species_data = iris_df[iris_df['species'] == species_name][feature]
        # iris_df['species'] == species_name -> boolean mask (True where match)
        # [feature]                          -> select the feature column

        ax.hist(
            species_data,
            bins=15,               # Divide into 15 equal-width bars
            alpha=0.6,             # 60% opacity (so overlapping is visible)
            color=color,           # Species-specific color
            label=species_name,    # Used in the legend
            edgecolor='white',     # White border between bars
            linewidth=0.5
        )

    # Formatting the subplot
    ax.set_title(feature, fontsize=11, fontweight='bold')
    ax.set_xlabel("Value (cm)", fontsize=9)
    ax.set_ylabel("Count (# of flowers)", fontsize=9)
    ax.legend(fontsize=8, title="Species")
    ax.grid(axis='y', alpha=0.3)   # Subtle horizontal grid lines only

plt.tight_layout()
save_plot(f"{PLOTS_FOLDER}/03_histograms.png")

print("    What histograms tell us:")
print("    - Sepal Length: all 3 species overlap heavily -> weak separator")
print("    - Petal Length: BIMODAL (two peaks) -> setosa clearly separated")
print("    - Petal Width : setosa at 0.1-0.6cm vs others at 1.0-2.5cm")
print("    - Petal features = STRONGEST SEPARATORS between classes")


# =============================================================================
# EDA SECTION 6: BOXPLOTS
# =============================================================================

# -----------------------------------------------------------------------------
# What is a Boxplot?
# -----------------------------------------------------------------------------
# A boxplot summarizes the distribution of a feature using 5 numbers:
#
#   |--------[====|====]--------|   <- this is a boxplot (simplified)
#
#   Whisker (left)  -> minimum value (excluding outliers)
#   Box left edge   -> 25th percentile (Q1) — 25% of data is below this
#   Box middle line -> MEDIAN (50th percentile) — middle value
#   Box right edge  -> 75th percentile (Q3) — 75% of data is below this
#   Whisker (right) -> maximum value (excluding outliers)
#   Individual dots -> OUTLIERS (values unusually far from the median)
#
# Box width = IQR (Interquartile Range) = Q3 - Q1
#   Small IQR -> values are tightly clustered
#   Large IQR -> values are more spread out
#
# WHAT BOXPLOTS TELL US ABOUT IRIS:
#   - How spread out each species is for each feature
#   - Whether species are cleanly separated or overlapping
#   - Which features have outliers

print("\n" + "=" * 65)
print("6.  GENERATING BOXPLOTS (feature distributions by species)...")
print("=" * 65)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(
    "Feature Distribution by Species (Box Plots)",
    fontsize=16, fontweight='bold', y=1.01
)
axes_flat = axes.flatten()

for idx, feature in enumerate(feature_columns):
    ax = axes_flat[idx]

    # sns.boxplot() draws a boxplot for each category on the x-axis
    # x        -> the categorical variable (species) on x-axis
    # y        -> the numeric variable (measurement) on y-axis
    # hue      -> same as x here; needed to apply palette in newer seaborn
    # palette  -> dictionary of species -> color
    # legend   -> False because we're putting species on x-axis already
    sns.boxplot(
        data=iris_df,
        x='species',
        y=feature,
        hue='species',
        palette=SPECIES_PALETTE,
        width=0.5,             # Width of each box (0 to 1)
        linewidth=1.5,         # Thickness of box outlines
        flierprops=dict(       # Style of outlier dots
            marker='o',
            markersize=6,
            markerfacecolor='gray',
            alpha=0.6
        ),
        ax=ax,
        legend=False
    )

    ax.set_title(feature, fontsize=11, fontweight='bold')
    ax.set_xlabel("Species", fontsize=9)
    ax.set_ylabel("Value (cm)", fontsize=9)
    ax.tick_params(axis='x', rotation=10)   # Slight rotation on x labels
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
save_plot(f"{PLOTS_FOLDER}/04_boxplots.png")

print("    What boxplots tell us:")
print("    - Setosa has a VERY small petal box -> tightly grouped, easy to classify")
print("    - Virginica has the LARGEST petal measurements -> good separator")
print("    - Sepal Width boxplots OVERLAP heavily -> not a great separator")
print("    - A few outliers exist in Sepal Width for Setosa")


# =============================================================================
# EDA SECTION 7: BONUS — VIOLIN PLOTS
# =============================================================================

# -----------------------------------------------------------------------------
# What is a Violin Plot?
# -----------------------------------------------------------------------------
# A violin plot combines:
#   - Boxplot         -> shows Q1, median, Q3, whiskers
#   - KDE (density)   -> shows the SHAPE of the distribution
#
# The WIDTH of the violin at any point = how many data points are there.
# A wide section means many flowers have that measurement value.
#
# WHY USE VIOLIN OVER BOXPLOT?
#   Boxplots hide the shape of the distribution.
#   Violin plots reveal multimodal distributions (multiple peaks).
#   The inner="box" argument draws a mini boxplot inside the violin.

print("\n" + "=" * 65)
print("7.  GENERATING VIOLIN PLOTS (shape + distribution in one)...")
print("=" * 65)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(
    "Feature Distribution by Species (Violin Plots)",
    fontsize=16, fontweight='bold', y=1.01
)
axes_flat = axes.flatten()

for idx, feature in enumerate(feature_columns):
    ax = axes_flat[idx]

    sns.violinplot(
        data=iris_df,
        x='species',
        y=feature,
        hue='species',
        palette=SPECIES_PALETTE,
        inner='box',           # Draw a mini boxplot inside each violin
                               # Other options: 'quartile', 'point', 'stick'
        linewidth=1.2,
        alpha=0.8,
        ax=ax,
        legend=False
    )

    ax.set_title(feature, fontsize=11, fontweight='bold')
    ax.set_xlabel("Species", fontsize=9)
    ax.set_ylabel("Value (cm)", fontsize=9)
    ax.tick_params(axis='x', rotation=10)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
save_plot(f"{PLOTS_FOLDER}/05_violin_plots.png")

print("    What violin plots tell us:")
print("    - Petal Length for Setosa is VERY NARROW violin -> tightly clustered")
print("    - Sepal Width shows wider violins -> more variation within species")


# =============================================================================
# EDA SECTION 8: INDIVIDUAL FEATURE ANALYSIS
# =============================================================================

# -----------------------------------------------------------------------------
# Swarm Plot (all individual data points shown)
# -----------------------------------------------------------------------------
# A swarm plot shows EVERY data point as a dot,
# arranged so that dots don't overlap.
# Unlike histograms or boxplots, you see the EXACT distribution
# without any summarization.
# This is great for small datasets like Iris (only 150 points).

print("\n" + "=" * 65)
print("8.  GENERATING SWARM PLOT (shows every individual data point)...")
print("=" * 65)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(
    "Individual Data Points by Species (Swarm Plots)",
    fontsize=16, fontweight='bold', y=1.01
)
axes_flat = axes.flatten()

for idx, feature in enumerate(feature_columns):
    ax = axes_flat[idx]

    sns.swarmplot(
        data=iris_df,
        x='species',
        y=feature,
        hue='species',
        palette=SPECIES_PALETTE,
        size=5,                # Dot size
        alpha=0.85,
        ax=ax,
        legend=False
    )

    ax.set_title(feature, fontsize=11, fontweight='bold')
    ax.set_xlabel("Species", fontsize=9)
    ax.set_ylabel("Value (cm)", fontsize=9)
    ax.tick_params(axis='x', rotation=10)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
save_plot(f"{PLOTS_FOLDER}/06_swarm_plots.png")

# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 65)
print("EDA COMPLETE — KEY FINDINGS SUMMARY")
print("=" * 65)

print("""
  STRUCTURE:
  - 150 samples x 5 columns (4 features + 1 label)
  - 0 missing values -> no cleaning required
  - Perfectly balanced: 50 samples per species (33.3% each)

  STATISTICAL OBSERVATIONS:
  - Petal Length has the MOST variation (std = 1.77 cm)
  - Sepal Width is the MOST consistent (std = 0.44 cm)
  - Setosa has the SMALLEST petals by a large margin

  CORRELATION FINDINGS:
  - Petal Length & Petal Width are STRONGLY correlated (r=0.96)
  - Petal Length & Sepal Length are STRONGLY correlated (r=0.87)
  - Sepal Width is mostly INDEPENDENT from petal measurements

  CLASSIFICATION INSIGHTS (from visualizations):
  - Best feature pair: Petal Length vs Petal Width
  - Setosa is COMPLETELY SEPARABLE from the other two species
  - Versicolor & Virginica have some overlap -> slightly harder to classify
  - Petal features are MORE DISCRIMINATIVE than sepal features
  - Sepal Width alone is the WEAKEST predictor

  PLOTS GENERATED IN: outputs/eda_plots/
  01_correlation_heatmap.png
  02_pairplot.png
  03_histograms.png
  04_boxplots.png
  05_violin_plots.png
  06_swarm_plots.png
""")

print("[OK] EDA complete! All plots saved to 'outputs/eda_plots/'")
print("     NOTE: No preprocessing has been done yet.")
