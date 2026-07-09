# =============================================================================
# FILE: 02_eda.py
# STEP 2: Exploratory Data Analysis (EDA)
# =============================================================================
# PURPOSE:
#   - Understand the statistical properties of the dataset
#   - Visualize the distribution of each feature
#   - Explore relationships between features and species
#   - Save all plots to outputs/plots/
# =============================================================================

import pandas as pd          # For loading and manipulating the dataset
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving files
import matplotlib.pyplot as plt  # For creating charts and plots
import seaborn as sns         # For beautiful statistical visualizations
import os                     # For creating directories if they don't exist

# -----------------------------------------------------------------------------
# SETUP: Create output folder for plots if it doesn't exist
# -----------------------------------------------------------------------------
# os.makedirs() creates the folder (and any missing parent folders).
# exist_ok=True means: don't throw an error if the folder already exists.

plots_folder = "outputs/plots"
os.makedirs(plots_folder, exist_ok=True)

# -----------------------------------------------------------------------------
# STEP 2.1: Load the Dataset
# -----------------------------------------------------------------------------
# We reload the data here so each script is self-contained and can run
# independently without depending on other scripts being run first.

df = pd.read_csv("data/iris.csv")

# Rename columns to remove spaces for easier coding
# Some CSV versions may have spaces in names like "sepal length (cm)"
# We standardize them here.
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
# .strip()   -> removes leading/trailing whitespace
# .lower()   -> converts to lowercase
# .replace() -> replaces spaces with underscores

print("Columns after cleanup:", list(df.columns))

# Define the feature columns and the target column
# Feature columns = the measurements used to make predictions
# Target column   = what we are trying to predict (the species)
feature_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
target_column   = 'species'

# -----------------------------------------------------------------------------
# STEP 2.2: Statistical Summary
# -----------------------------------------------------------------------------
# df.describe() gives statistical metrics for each numeric column:
#   count  -> number of non-null values
#   mean   -> average value
#   std    -> standard deviation (how spread out the data is)
#   min    -> smallest value
#   25%    -> 1st quartile (25% of data falls below this)
#   50%    -> median (middle value)
#   75%    -> 3rd quartile (75% of data falls below this)
#   max    -> largest value

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)
print(df.describe())

# -----------------------------------------------------------------------------
# STEP 2.3: Group Statistics by Species
# -----------------------------------------------------------------------------
# df.groupby('species').mean() calculates the average of each feature
# for each species separately ? very useful to see what makes each
# species different from the others.

print("\n" + "=" * 60)
print("AVERAGE FEATURE VALUES PER SPECIES")
print("=" * 60)
species_group_means = df.groupby(target_column)[feature_columns].mean()
print(species_group_means)

# =============================================================================
# VISUALIZATIONS
# =============================================================================

# Set seaborn style for prettier plots
# "whitegrid" adds a subtle background grid for easier reading
sns.set_style("whitegrid")

# Set a consistent color palette for the 3 species
# This ensures all plots use the same colors for the same species
species_palette = {
    "Iris-setosa":     "#E74C3C",   # Red
    "Iris-versicolor": "#3498DB",   # Blue
    "Iris-virginica":  "#2ECC71"    # Green
}

# -----------------------------------------------------------------------------
# PLOT 1: Histogram ? Distribution of Each Feature
# -----------------------------------------------------------------------------
# A histogram shows how values are spread across a range.
# We plot one histogram per feature to understand value distributions.

print("\n[PLOT] Generating Plot 1: Feature Distributions (Histogram)...")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
# plt.subplots(2, 2) creates a grid of 2 rows ? 2 columns = 4 subplots
# figsize=(12, 8) sets the total figure width=12 inches, height=8 inches
# axes is a 2D array of subplot objects ? axes[0][0] is top-left, etc.

fig.suptitle("Feature Distributions", fontsize=16, fontweight='bold')
# suptitle() adds a title above all 4 subplots

# Flatten the 2D axes array into a 1D list so we can loop through it easily
axes_flat = axes.flatten()  # Now it's [ax1, ax2, ax3, ax4]

for index, feature in enumerate(feature_columns):
    # enumerate() gives us both the index (0,1,2,3) and the feature name
    ax = axes_flat[index]  # Pick the correct subplot

    # Plot a histogram for each species on the same subplot
    for species_name, color in species_palette.items():
        # Filter rows where species == current species_name
        species_data = df[df[target_column] == species_name][feature]

        ax.hist(species_data, bins=15, alpha=0.6, color=color,
                label=species_name, edgecolor='white')
        # bins=15   -> divide data into 15 bars
        # alpha=0.6 -> 60% opacity so overlapping histograms are visible
        # edgecolor -> white border between bars

    ax.set_title(feature.replace("_", " ").title(), fontsize=12)
    ax.set_xlabel("Value (cm)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

plt.tight_layout()  # Automatically adjusts spacing so nothing overlaps
plot1_path = f"{plots_folder}/01_feature_distributions.png"
plt.savefig(plot1_path, dpi=150, bbox_inches='tight')
# dpi=150        -> resolution (dots per inch) ? higher = sharper image
# bbox_inches    -> makes sure nothing is cut off at the edges
plt.close()  # Close the figure to free memory
print(f"   [OK] Saved: {plot1_path}")

# -----------------------------------------------------------------------------
# PLOT 2: Box Plot ? Feature Spread by Species
# -----------------------------------------------------------------------------
# A box plot shows:
#   - The median (middle line in the box)
#   - The interquartile range (the box itself = 25th to 75th percentile)
#   - Outliers (individual dots outside the whiskers)
# This helps us see which features best separate the species.

print("[PLOT] Generating Plot 2: Box Plots...")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Feature Distribution by Species (Box Plots)",
             fontsize=16, fontweight='bold')
axes_flat = axes.flatten()

for index, feature in enumerate(feature_columns):
    ax = axes_flat[index]

    # sns.boxplot() draws a box plot
    # x=target_column -> x-axis shows species names
    # y=feature       -> y-axis shows the feature values
    # palette         -> colors for each species
    sns.boxplot(data=df, x=target_column, y=feature,
                palette=species_palette, ax=ax)

    ax.set_title(feature.replace("_", " ").title(), fontsize=12)
    ax.set_xlabel("Species")
    ax.set_ylabel("Value (cm)")
    ax.tick_params(axis='x', rotation=15)  # Rotate x labels slightly

plt.tight_layout()
plot2_path = f"{plots_folder}/02_boxplots_by_species.png"
plt.savefig(plot2_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {plot2_path}")

# -----------------------------------------------------------------------------
# PLOT 3: Correlation Heatmap
# -----------------------------------------------------------------------------
# A correlation heatmap shows how strongly each pair of features is related.
# Values range from -1 to +1:
#   +1.0 -> perfectly positively correlated (both increase together)
#    0.0 -> no correlation
#   -1.0 -> perfectly negatively correlated (one increases, other decreases)

print("[PLOT] Generating Plot 3: Correlation Heatmap...")

fig, ax = plt.subplots(figsize=(8, 6))

# Calculate correlations ? only numeric columns
numeric_df = df[feature_columns]
correlation_matrix = numeric_df.corr()  # Returns a 4x4 correlation table

# Draw the heatmap using seaborn
sns.heatmap(
    correlation_matrix,
    annot=True,          # Show correlation values inside each cell
    fmt=".2f",           # Format numbers to 2 decimal places
    cmap="coolwarm",     # Color map: blue (negative) to red (positive)
    center=0,            # Center the color scale at 0
    linewidths=0.5,      # Add thin lines between cells
    ax=ax
)

ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight='bold')
plt.tight_layout()
plot3_path = f"{plots_folder}/03_correlation_heatmap.png"
plt.savefig(plot3_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {plot3_path}")

# -----------------------------------------------------------------------------
# PLOT 4: Pair Plot ? All Features vs All Features
# -----------------------------------------------------------------------------
# A pair plot draws scatter plots for every pair of features.
# The diagonal shows the distribution (KDE) of each feature individually.
# This is great for spotting patterns and linear separability between classes.

print("[PLOT] Generating Plot 4: Pair Plot...")

pair_plot = sns.pairplot(
    df,
    hue=target_column,       # Color the dots by species
    palette=species_palette,  # Use our defined colors
    diag_kind="kde",          # Diagonal: smooth curve instead of histogram
    plot_kws={"alpha": 0.7}   # Semi-transparent dots for overlapping regions
)

pair_plot.fig.suptitle("Pair Plot of All Features by Species",
                        y=1.02, fontsize=14, fontweight='bold')
plot4_path = f"{plots_folder}/04_pair_plot.png"
pair_plot.savefig(plot4_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {plot4_path}")

# -----------------------------------------------------------------------------
# PLOT 5: Violin Plot ? Richer Distribution View
# -----------------------------------------------------------------------------
# A violin plot is like a box plot but also shows the full distribution shape.
# Wider sections = more data points at that value.

print("[PLOT] Generating Plot 5: Violin Plots...")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Feature Distribution by Species (Violin Plots)",
             fontsize=16, fontweight='bold')
axes_flat = axes.flatten()

for index, feature in enumerate(feature_columns):
    ax = axes_flat[index]
    sns.violinplot(data=df, x=target_column, y=feature,
                   palette=species_palette, ax=ax, inner="box")
    # inner="box" -> show a mini box plot inside each violin

    ax.set_title(feature.replace("_", " ").title(), fontsize=12)
    ax.set_xlabel("Species")
    ax.set_ylabel("Value (cm)")
    ax.tick_params(axis='x', rotation=15)

plt.tight_layout()
plot5_path = f"{plots_folder}/05_violin_plots.png"
plt.savefig(plot5_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {plot5_path}")

print("\n[OK] Step 2 Complete: EDA finished! All plots saved to outputs/plots/")
print("   -> Next: Run 03_preprocess.py for data preprocessing & splitting")
