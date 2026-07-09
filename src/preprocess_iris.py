# =============================================================================
# FILE: preprocess_iris.py
# PURPOSE: Preprocess the Iris Dataset — the essential step BEFORE training
# =============================================================================
#
# WHY IS PREPROCESSING IMPORTANT?
# --------------------------------
# Raw data is almost never ready for a machine learning model directly.
# Preprocessing solves these problems:
#
#   PROBLEM 1 — Wrong data types:
#     ML models work with NUMBERS only.
#     The species column is text (e.g., "setosa") — it must be converted to 0, 1, 2.
#
#   PROBLEM 2 — Different feature scales:
#     sepal_length: 4.3 to 7.9  (range ~3.6)
#     petal_width:  0.1 to 2.5  (range ~2.4)
#     While ranges look similar here, MANY real datasets have features
#     in completely different scales (e.g., salary $30k-$200k vs age 20-70).
#     Features with LARGER values can unfairly dominate distance-based models
#     like KNN and SVM — scaling fixes this.
#
#   PROBLEM 3 — Biased evaluation:
#     If we train on ALL the data and test on the same data, the model
#     just "memorizes" it. We need a SEPARATE test set the model has never
#     seen, to honestly measure real-world performance.
#
#   PROBLEM 4 — Data leakage:
#     If test data influences training decisions (like scaling),
#     your accuracy estimates will be falsely optimistic.
#     The correct order is: fit on train → transform train → transform test.
#
# =============================================================================

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------

from sklearn import datasets
# The sklearn.datasets module gives us access to classic datasets like Iris.
# Using the built-in loader means no CSV file is needed.

from sklearn.model_selection import train_test_split
# train_test_split is a function that randomly splits arrays into two parts:
# a training portion and a testing portion.
# We import it directly from the model_selection submodule.

from sklearn.preprocessing import LabelEncoder, StandardScaler
# LabelEncoder  -> converts text class names ('setosa') into integers (0, 1, 2)
# StandardScaler -> scales each feature to have mean=0 and std deviation=1

import pandas as pd    # For DataFrame display and manipulation
import numpy as np     # For numerical operations on arrays

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # For creating plots
import seaborn as sns             # For statistical visualizations

import os
os.makedirs("outputs/preprocessing_plots", exist_ok=True)

# Helper function to save plots
def save_plot(path):
    """Save the current figure and close it."""
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [SAVED] {path}")

print("=" * 65)
print("IRIS DATASET - PREPROCESSING PIPELINE")
print("=" * 65)


# =============================================================================
# STEP 1: LOAD THE DATASET
# =============================================================================
# We load from sklearn's built-in loader (same as previous scripts).
# This returns a Bunch object with .data, .target, .feature_names, etc.

iris_bunch = datasets.load_iris()

# Convert to a full DataFrame (features + species column) for easy viewing.
# This is for DISPLAY only — we'll separate X and y right after.

iris_df = pd.DataFrame(
    data=iris_bunch.data,
    columns=iris_bunch.feature_names
)
iris_df['species'] = [
    iris_bunch.target_names[code]
    for code in iris_bunch.target
]

print("\n[STEP 1] Dataset loaded")
print(f"         Shape: {iris_df.shape}  (rows x columns)")
print(f"         Columns: {list(iris_df.columns)}")


# =============================================================================
# STEP 2: SEPARATE FEATURES (X) AND TARGET (y)
# =============================================================================
#
# In supervised machine learning, every dataset has two parts:
#
#   X = Features (inputs / predictors / independent variables)
#       These are the columns the model LEARNS FROM.
#       The model sees X and tries to figure out what y should be.
#       In Iris: the 4 measurement columns (sepal/petal length & width)
#
#   y = Target (output / label / dependent variable)
#       This is the column the model tries to PREDICT.
#       In Iris: the species name (setosa / versicolor / virginica)
#
# Why separate them?
#   All sklearn functions expect X and y as separate arguments.
#   It's a universal convention in ML: model.fit(X_train, y_train)
#
# NOTATION:
#   Capital X -> 2D matrix (multiple columns)  shape: (150, 4)
#   Lowercase y -> 1D array (single column)    shape: (150,)

feature_columns = ['sepal length (cm)', 'sepal width (cm)',
                   'petal length (cm)', 'petal width (cm)']
# This is a Python LIST containing the exact column names.
# We define it as a variable so we can reuse it throughout the script.

# --- Separate X (features) ---
X = iris_df[feature_columns]
# iris_df[feature_columns] -> selects ONLY the 4 measurement columns.
# The result is a 2D DataFrame with shape (150, 4).
# X contains NO information about what species the flower is.

# --- Separate y (target) ---
y = iris_df['species']
# iris_df['species'] -> selects only the species text column.
# The result is a 1D Series with shape (150,).
# y contains ONLY the answer (what species each flower is).

print("\n" + "=" * 65)
print("[STEP 2] FEATURES (X) AND TARGET (y) SEPARATED")
print("=" * 65)
print(f"\n  X (features) shape : {X.shape}")
print(f"  y (target)   shape : {y.shape}")
print(f"\n  X - First 5 rows:")
print(X.head().to_string(index=True))
print(f"\n  y - First 10 values:")
print(list(y[:10]))
print(f"\n  Unique y values: {list(y.unique())}")


# =============================================================================
# STEP 3: ENCODE TARGET LABELS
# =============================================================================
#
# Machine learning algorithms work with NUMBERS, not text strings.
# 'setosa', 'versicolor', 'virginica' -> 0, 1, 2
#
# LabelEncoder works by:
#   Step 1 (.fit)      -> scans all unique values in y, sorts them alphabetically
#   Step 2 (.transform) -> assigns an integer to each unique value (0, 1, 2...)
#   .fit_transform()   -> does BOTH steps in one call
#
# WHY ALPHABETICAL?
#   LabelEncoder always assigns numbers in alphabetical order:
#   setosa(s) -> 0, versicolor(v) -> 1, virginica(v) -> 2
#   Note: both start with 'v', so 'versicolor' < 'virginica' alphabetically.
#
# NOTE: For the iris dataset, sklearn's iris_bunch.target already gives
# us integers (0, 1, 2). Using LabelEncoder on text labels demonstrates
# the correct real-world workflow where you DO have text labels.

label_encoder = LabelEncoder()
# LabelEncoder() creates an INSTANCE of the encoder object.
# An instance is like a blank template that learns from your specific data.

y_encoded = label_encoder.fit_transform(y)
# .fit_transform(y):
#   .fit()      -> learns the unique classes: ['setosa', 'versicolor', 'virginica']
#   .transform() -> converts text to numbers: 'setosa'->0, 'versicolor'->1, etc.
# y_encoded is now a NumPy array of integers: [0, 0, 0, ..., 1, 1, ..., 2, 2, 2]

print("\n" + "=" * 65)
print("[STEP 3] TARGET LABEL ENCODING")
print("=" * 65)
print("\n  Encoding mapping:")
for class_code, class_name in enumerate(label_encoder.classes_):
    # enumerate() gives (index, value) pairs
    # label_encoder.classes_ stores ['setosa', 'versicolor', 'virginica']
    print(f"    {class_name!r:>14}  ->  {class_code}")
    # !r adds quotes around the string for clarity

print(f"\n  Original y (first 10) : {list(y[:10])}")
print(f"  Encoded  y (first 10) : {list(y_encoded[:10])}")
print(f"  y_encoded dtype       : {y_encoded.dtype}")
# dtype should be int32 or int64


# =============================================================================
# STEP 4: CHECK WHETHER SCALING IS REQUIRED
# =============================================================================
#
# WHAT IS SCALING?
#   Scaling transforms feature values so they are all on a SIMILAR scale.
#   StandardScaler specifically scales each feature to have:
#     - Mean (average) = 0
#     - Standard Deviation = 1
#
# This is called "Standardization" (Z-score normalization).
# The formula for each value is:
#     z = (x - mean) / std_deviation
#
# WHEN IS SCALING REQUIRED?
#   YES (required):
#     - SVM (Support Vector Machine) -> finds boundaries by measuring distances
#     - KNN (K-Nearest Neighbors)    -> classifies by nearest distance
#     - Logistic Regression          -> gradient descent converges faster when scaled
#     - Neural Networks              -> required for stable training
#
#   NO (not required):
#     - Decision Tree  -> makes splits based on thresholds, not distances
#     - Random Forest  -> collection of Decision Trees, same reason
#     - Naive Bayes    -> works with probabilities, not distances
#
# FOR IRIS:
#   Even though Iris features are already in similar units (all in cm),
#   the RANGES are different:
#     sepal_length: 4.3 to 7.9 cm  (mean ~5.84)
#     petal_width:  0.1 to 2.5 cm  (mean ~1.20)
#   For SVM and KNN specifically, scaling is strongly recommended.
#   We scale here to ensure correct behavior across ALL model types.

print("\n" + "=" * 65)
print("[STEP 4] SCALING ANALYSIS — Is Scaling Required?")
print("=" * 65)

print("\n  Feature statistics BEFORE scaling:")
print(f"  {'Feature':<25} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
print("  " + "-" * 62)

for col in feature_columns:
    col_data = X[col]
    print(f"  {col:<25} {col_data.mean():>8.3f} {col_data.std():>8.3f} "
          f"{col_data.min():>8.3f} {col_data.max():>8.3f}")

print("\n  Conclusion:")
print("  - Features are all in cm (same unit) but have DIFFERENT means")
print("  - sepal_length mean=5.84 vs petal_width mean=1.20")
print("  - For distance-based models (SVM, KNN), scaling is REQUIRED")
print("  - We will apply StandardScaler AFTER the train/test split")
print("  - IMPORTANT: Scaler MUST be fit ONLY on training data (not test data)")


# =============================================================================
# STEP 5: TRAIN/TEST SPLIT
# =============================================================================
#
# WHAT IS A TRAIN/TEST SPLIT?
# ----------------------------
# We divide the entire dataset into two separate, non-overlapping sets:
#
#   Training set (80%):
#     - The model LEARNS from this data
#     - It sees both X_train (features) and y_train (correct answers)
#     - It adjusts its internal parameters to minimize prediction errors
#     - 80% of 150 = 120 samples
#
#   Test set (20%):
#     - The model has NEVER seen this data during training
#     - We use it to simulate "real-world" prediction (new, unknown flowers)
#     - We give the model X_test (features) and compare its predictions
#       against y_test (the true answers we hid from it)
#     - 20% of 150 = 30 samples
#
# WHY 80/20?
#   - It's a widely used default split ratio in ML.
#   - 80% training: gives the model enough data to learn patterns.
#   - 20% testing: gives enough samples to measure performance reliably.
#   - Common alternatives: 70/30, 75/25, or 90/10 (for large datasets)
#
# WHY RANDOM?
#   If we just split the first 120 rows for training and last 30 for testing,
#   the training set would contain ONLY setosa and versicolor (they appear first).
#   The model would never see virginica during training!
#   Random shuffling ensures all 3 species appear in BOTH sets.
#
# WHY STRATIFY?
#   Even random splitting might give unbalanced class distributions.
#   stratify=y_encoded ensures the SAME class ratio appears in both sets.
#   Without it: train might have 45 setosa but only 35 virginica (unbalanced).
#   With it: train has exactly 40 of EACH species (perfectly balanced).
#
# WHY random_state=42?
#   random_state is a "seed" for the random number generator.
#   Using a fixed seed means the SAME split is produced every time we run.
#   Without it, every run would produce a different split -> different results.
#   42 is a common convention (a nod to "The Hitchhiker's Guide to the Galaxy").

RANDOM_STATE = 42    # Fixed seed for reproducibility
TEST_SIZE    = 0.2   # 20% goes to test set, 80% goes to training set

X_train, X_test, y_train, y_test = train_test_split(
    X,              # Feature matrix (150 x 4) — the inputs
    y_encoded,      # Target array  (150,)     — the outputs (encoded as integers)
    test_size=TEST_SIZE,          # 20% -> test, 80% -> train
    random_state=RANDOM_STATE,    # Fixed seed for reproducibility
    stratify=y_encoded            # Maintain the same class ratio in both sets
)
# train_test_split returns 4 arrays in this order:
#   X_train -> training features (120 x 4)
#   X_test  -> test features     (30 x 4)
#   y_train -> training labels   (120,)
#   y_test  -> test labels       (30,)

print("\n" + "=" * 65)
print("[STEP 5] TRAIN / TEST SPLIT (80% train, 20% test)")
print("=" * 65)
print(f"\n  Total dataset      : {len(X)} samples")
print(f"  Training samples   : {len(X_train)} ({len(X_train)/len(X)*100:.0f}%)")
print(f"  Test samples       : {len(X_test)} ({len(X_test)/len(X)*100:.0f}%)")
print(f"  random_state       : {RANDOM_STATE} (fixed seed for reproducibility)")
print(f"  stratify           : True (balanced classes in both sets)")

print(f"\n  X_train shape  : {X_train.shape}   <- 120 samples, 4 features")
print(f"  X_test shape   : {X_test.shape}    <- 30 samples, 4 features")
print(f"  y_train shape  : {y_train.shape}     <- 120 labels")
print(f"  y_test shape   : {y_test.shape}      <- 30 labels")

# Show class distribution in each set
print("\n  Class distribution after stratified split:")
print(f"\n  {'Species':<14} {'Train Count':>13} {'Train %':>9} {'Test Count':>12} {'Test %':>9}")
print("  " + "-" * 62)
for code, name in enumerate(label_encoder.classes_):
    train_count = np.sum(y_train == code)
    test_count  = np.sum(y_test  == code)
    train_pct   = train_count / len(y_train) * 100
    test_pct    = test_count  / len(y_test)  * 100
    print(f"  {name:<14} {train_count:>13} {train_pct:>8.1f}% {test_count:>12} {test_pct:>8.1f}%")
    # np.sum(y_train == code) -> counts how many elements in y_train equal 'code'

print("\n  [OK] Each species has EQUAL representation in both train and test sets.")


# =============================================================================
# STEP 6: FEATURE SCALING — StandardScaler
# =============================================================================
#
# CRITICAL RULE — FIT ON TRAIN, TRANSFORM BOTH:
# -----------------------------------------------
# The scaler must LEARN the scaling parameters (mean, std) from the
# TRAINING DATA ONLY. Then apply those same parameters to the test data.
#
# WRONG way (causes data leakage):
#   scaler.fit_transform(X_train)   <- OK
#   scaler.fit_transform(X_test)    <- WRONG! Re-fitting on test data!
#
# CORRECT way:
#   scaler.fit_transform(X_train)   <- learns mean/std from training data
#   scaler.transform(X_test)        <- applies training mean/std to test data
#
# WHY IS FIT ON TEST DATA WRONG?
#   If we fit the scaler on test data, we're letting test data influence
#   how we process training data (indirectly). This is called DATA LEAKAGE.
#   It makes test accuracy look better than it really is.
#   In production, you'll never have test data to fit on anyway —
#   new data arrives one sample at a time!

scaler = StandardScaler()
# StandardScaler() creates a scaler object.
# Initially, it knows nothing — it hasn't learned any mean or std yet.

# FIT on training data + TRANSFORM training data (one combined step)
X_train_scaled = scaler.fit_transform(X_train)
# .fit_transform() does:
#   1. .fit(X_train)      -> calculates mean and std for each of the 4 features
#                            using ONLY the 120 training samples
#   2. .transform(X_train) -> applies: z = (x - mean) / std to every value
# Result: X_train_scaled is a NumPy array where each feature has mean=0, std=1

# TRANSFORM test data using the SAME mean/std learned from training
X_test_scaled = scaler.transform(X_test)
# .transform() ONLY (no re-fitting!) applies the training mean/std to X_test.
# This ensures test data is scaled the same way as training data.

print("\n" + "=" * 65)
print("[STEP 6] FEATURE SCALING — StandardScaler")
print("=" * 65)

print("\n  Scaler learned from TRAINING data:")
print(f"  {'Feature':<25} {'Mean':>10} {'Std Dev':>10}")
print("  " + "-" * 48)
for feature, mean_val, std_val in zip(feature_columns, scaler.mean_, scaler.scale_):
    # scaler.mean_  -> array of learned means (one per feature)
    # scaler.scale_ -> array of learned std deviations (one per feature)
    print(f"  {feature:<25} {mean_val:>10.4f} {std_val:>10.4f}")

print(f"\n  BEFORE scaling — X_train first 3 rows:")
print(f"  {X_train.values[:3]}")

print(f"\n  AFTER scaling — X_train_scaled first 3 rows:")
print(f"  {X_train_scaled[:3].round(4)}")

print(f"\n  Verification — Means after scaling (should be ~0):")
means_after = X_train_scaled.mean(axis=0).round(6)
print(f"  {means_after}")

print(f"\n  Verification — Std after scaling (should be ~1):")
stds_after = X_train_scaled.std(axis=0).round(6)
print(f"  {stds_after}")
# If StandardScaler worked correctly, all means should be ~0
# and all standard deviations should be ~1


# =============================================================================
# STEP 7: VISUALIZE — BEFORE vs AFTER SCALING
# =============================================================================

print("\n" + "=" * 65)
print("[STEP 7] GENERATING BEFORE vs AFTER SCALING PLOT...")
print("=" * 65)

# Short feature names for chart labels
short_names = ['Sepal\nLength', 'Sepal\nWidth', 'Petal\nLength', 'Petal\nWidth']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# 1 row, 2 columns of subplots: left = before, right = after

fig.suptitle(
    "Feature Distributions: Before vs After StandardScaler",
    fontsize=14, fontweight='bold'
)

# --- LEFT SUBPLOT: Before Scaling ---
ax_before = axes[0]
X_train_array = np.array(X_train)   # Convert DataFrame to NumPy for plotting

# Draw a boxplot for the raw unscaled training features
ax_before.boxplot(
    X_train_array,
    labels=short_names,
    patch_artist=True,          # Fill boxes with color
    boxprops=dict(facecolor='#AED6F1', color='#2980B9'),
    medianprops=dict(color='#E74C3C', linewidth=2),
    whiskerprops=dict(color='#2980B9'),
    capprops=dict(color='#2980B9'),
    flierprops=dict(marker='o', markerfacecolor='gray', markersize=5, alpha=0.5)
)
ax_before.set_title("BEFORE Scaling (raw values)", fontsize=12, fontweight='bold')
ax_before.set_ylabel("Value (cm)", fontsize=10)
ax_before.set_xlabel("Feature", fontsize=10)
ax_before.grid(axis='y', alpha=0.3)
ax_before.axhline(y=0, color='gray', linestyle='--', alpha=0.3)

# Add mean annotations above each box
for i, col in enumerate(feature_columns):
    mean_val = X_train[col].mean()
    ax_before.annotate(
        f'mean={mean_val:.2f}',
        xy=(i+1, mean_val),                # Position at the mean
        xytext=(i+1, mean_val + 0.4),      # Slightly above the mean
        ha='center', fontsize=7.5,
        color='#2C3E50',
        arrowprops=dict(arrowstyle='->', color='gray', lw=0.8)
    )

# --- RIGHT SUBPLOT: After Scaling ---
ax_after = axes[1]

ax_after.boxplot(
    X_train_scaled,
    labels=short_names,
    patch_artist=True,
    boxprops=dict(facecolor='#A9DFBF', color='#1E8449'),
    medianprops=dict(color='#E74C3C', linewidth=2),
    whiskerprops=dict(color='#1E8449'),
    capprops=dict(color='#1E8449'),
    flierprops=dict(marker='o', markerfacecolor='gray', markersize=5, alpha=0.5)
)
ax_after.set_title("AFTER StandardScaler (mean=0, std=1)", fontsize=12, fontweight='bold')
ax_after.set_ylabel("Standardized Value (z-score)", fontsize=10)
ax_after.set_xlabel("Feature", fontsize=10)
ax_after.grid(axis='y', alpha=0.3)
ax_after.axhline(y=0, color='#E74C3C', linestyle='--', alpha=0.6, linewidth=1.5)
# The red dashed line at y=0 shows where the mean is after scaling

# Add mean=0 annotation
ax_after.text(0.5, 0.08, 'mean = 0 for all features',
             ha='center', transform=ax_after.transAxes,
             fontsize=9, color='#E74C3C',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#FADBD8', alpha=0.7))

plt.tight_layout()
save_plot("outputs/preprocessing_plots/01_before_after_scaling.png")


# =============================================================================
# STEP 8: VISUALIZE — CLASS DISTRIBUTION IN TRAIN vs TEST
# =============================================================================

print("[STEP 8] GENERATING CLASS DISTRIBUTION PLOT...")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(
    "Class Distribution After Stratified Train/Test Split",
    fontsize=14, fontweight='bold'
)

species_colors = ['#E74C3C', '#3498DB', '#2ECC71']
# Red, Blue, Green for Setosa, Versicolor, Virginica

for ax_idx, (set_name, y_labels) in enumerate(
        [("Training Set (80%)", y_train),
         ("Test Set (20%)",     y_test)]):

    ax = axes[ax_idx]

    # Count samples per class
    class_counts = [np.sum(y_labels == code) for code in range(3)]
    # List comprehension: for each code 0, 1, 2 -> count how many match in y_labels

    bars = ax.bar(
        label_encoder.classes_,   # X-axis labels: species names
        class_counts,             # Bar heights: counts per species
        color=species_colors,
        alpha=0.85,
        edgecolor='white',
        linewidth=1.5,
        width=0.5
    )

    # Add count labels on top of each bar
    for bar, count in zip(bars, class_counts):
        pct = count / len(y_labels) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,  # Center of bar (x-position)
            bar.get_height() + 0.3,              # Just above the bar (y-position)
            f'{count}\n({pct:.0f}%)',             # Label text
            ha='center', va='bottom',
            fontsize=10, fontweight='bold'
        )

    ax.set_title(f"{set_name}\n({len(y_labels)} samples)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Species", fontsize=10)
    ax.set_ylabel("Sample Count", fontsize=10)
    ax.set_ylim(0, max(class_counts) * 1.3)   # Add headroom above bars
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # Remove top and right borders for a cleaner look

plt.tight_layout()
save_plot("outputs/preprocessing_plots/02_class_distribution_split.png")


# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 65)
print("PREPROCESSING COMPLETE — SUMMARY")
print("=" * 65)

print(f"""
  STEP 1 - Dataset Loaded
           {iris_df.shape[0]} samples, {len(feature_columns)} features + 1 target

  STEP 2 - Features (X) and Target (y) Separated
           X shape: {X.shape}  (features matrix)
           y shape: {y.shape}  (target vector)

  STEP 3 - Labels Encoded
           'setosa'     -> 0
           'versicolor' -> 1
           'virginica'  -> 2

  STEP 4 - Scaling Check
           All features in cm but DIFFERENT means/ranges
           Scaling IS recommended for SVM, KNN, Logistic Regression

  STEP 5 - Train/Test Split (80/20 stratified)
           X_train: {X_train.shape}   y_train: {y_train.shape}
           X_test : {X_test.shape}    y_test : {y_test.shape}
           Each species: 40 train / 10 test (perfectly balanced)

  STEP 6 - StandardScaler Applied
           Fit ONLY on X_train (learned mean and std from training data)
           Transformed X_train_scaled: mean~0, std~1
           Transformed X_test_scaled : same scale (no data leakage)

  PREPROCESSED DATA READY:
           X_train_scaled -> {X_train_scaled.shape}
           X_test_scaled  -> {X_test_scaled.shape}
           y_train        -> {y_train.shape}
           y_test         -> {y_test.shape}

  PLOTS SAVED:
           outputs/preprocessing_plots/01_before_after_scaling.png
           outputs/preprocessing_plots/02_class_distribution_split.png
""")

print("[OK] Preprocessing complete! Data is ready for model training.")
print("     NOTE: We are NOT training any model yet.")
