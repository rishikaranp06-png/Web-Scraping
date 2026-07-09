# =============================================================================
# FILE: train_random_forest.py
# PURPOSE: Build and Train a Random Forest Classifier on the Iris Dataset
# =============================================================================
#
# WHY RANDOM FOREST IS A GREAT CHOICE FOR IRIS CLASSIFICATION
# ------------------------------------------------------------
# Random Forest is an ENSEMBLE learning method — it builds MANY decision
# trees and combines their results. Here's why it excels:
#
#  1. HIGH ACCURACY:
#     Instead of relying on one tree's opinion, it averages the votes
#     of 100+ trees. More "voters" = more reliable final answer.
#
#  2. HANDLES SMALL DATASETS WELL:
#     Iris has only 150 samples. Random Forest uses "bagging" (Bootstrap
#     Aggregating) — each tree sees a random SUBSET of training samples,
#     so even with limited data it learns diverse patterns.
#
#  3. ROBUST TO OVERFITTING:
#     A single Decision Tree can memorize training data (overfit).
#     Random Forest's averaging prevents this — it generalizes better.
#
#  4. HANDLES FEATURE CORRELATIONS:
#     We saw petal length & petal width are highly correlated (r=0.96).
#     Each tree only sees a random subset of features, so correlated
#     features don't dominate — the model still learns from all of them.
#
#  5. PROVIDES FEATURE IMPORTANCE:
#     After training, Random Forest tells us which features it found
#     most useful — a free bonus insight from the algorithm.
#
#  6. WORKS WITHOUT SCALING:
#     Unlike SVM or KNN, Random Forest makes splits based on thresholds,
#     not distances. Scaling is optional (but we still apply it for
#     consistency since our pipeline includes it).
#
#  7. FEW HYPERPARAMETERS TO TUNE:
#     The default settings usually work very well out of the box.
#     This makes it beginner-friendly and production-ready.
#
# ANALOGY:
#   Imagine asking 100 doctors to each diagnose a patient using different
#   subsets of test results. The final diagnosis = majority vote.
#   One doctor might be wrong, but 100 doctors together are rarely wrong.
#
# =============================================================================

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------

from sklearn import datasets
# sklearn.datasets contains built-in datasets like Iris.

from sklearn.model_selection import train_test_split
# Splits data into training and test sets.

from sklearn.preprocessing import LabelEncoder, StandardScaler
# LabelEncoder  -> converts text labels to integers (0, 1, 2)
# StandardScaler -> standardizes features to mean=0, std=1

from sklearn.ensemble import RandomForestClassifier
# RandomForestClassifier is inside sklearn.ensemble (ensemble = "group of models")
# It builds multiple Decision Trees and combines their predictions.

import pandas as pd    # For DataFrame operations and display
import numpy as np     # For numerical operations on arrays

import matplotlib
matplotlib.use("Agg")              # Non-interactive backend for saving plots
import matplotlib.pyplot as plt    # For creating visualizations

import seaborn as sns              # For statistical visualizations

import os
os.makedirs("outputs/model_plots", exist_ok=True)

# Helper to save and close plots
def save_plot(path):
    """Save the current matplotlib figure and close it."""
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [SAVED] {path}")


print("=" * 65)
print("RANDOM FOREST CLASSIFIER — TRAINING PIPELINE")
print("=" * 65)


# =============================================================================
# STEP 1: LOAD THE DATASET
# =============================================================================
# We replicate the full data loading + preprocessing pipeline here
# so this script is completely self-contained and runnable on its own.

iris_bunch = datasets.load_iris()
# load_iris() returns a Bunch object with .data, .target, .feature_names, etc.

# Build a full DataFrame (for display/reference)
iris_df = pd.DataFrame(
    data=iris_bunch.data,
    columns=iris_bunch.feature_names
)
iris_df['species'] = [
    iris_bunch.target_names[code]    # Map integer code -> species name string
    for code in iris_bunch.target
]

feature_columns = list(iris_bunch.feature_names)
# ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

print("\n[STEP 1] Dataset loaded")
print(f"         {iris_df.shape[0]} samples, {len(feature_columns)} features, 3 classes")


# =============================================================================
# STEP 2: SEPARATE FEATURES (X) AND TARGET (y)
# =============================================================================

X = iris_df[feature_columns]
# X -> a 2D DataFrame of shape (150, 4)
# These are the 4 measurements the model will learn from.

y = iris_df['species']
# y -> a 1D Series of shape (150,)
# These are the species labels (text) the model will learn to predict.

print("\n[STEP 2] Features and target separated")
print(f"         X shape: {X.shape}")
print(f"         y shape: {y.shape}")


# =============================================================================
# STEP 3: ENCODE TARGET LABELS
# =============================================================================

label_encoder = LabelEncoder()
# Creates a LabelEncoder instance (blank — hasn't learned anything yet).

y_encoded = label_encoder.fit_transform(y)
# .fit()      -> learns unique classes: ['setosa', 'versicolor', 'virginica']
# .transform()-> assigns integers in alphabetical order: 0, 1, 2
# Combined:      'setosa'->0, 'versicolor'->1, 'virginica'->2

print("\n[STEP 3] Labels encoded:")
for code, name in enumerate(label_encoder.classes_):
    print(f"         {name!r} -> {code}")


# =============================================================================
# STEP 4: TRAIN / TEST SPLIT (80% / 20%)
# =============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,             # Feature matrix: all 150 samples x 4 features
    y_encoded,     # Target array: all 150 encoded labels
    test_size=0.2,         # 20% -> test set (30 samples)
    random_state=42,       # Fixed seed -> same split every run
    stratify=y_encoded     # Maintain class proportions (40/40/40 train, 10/10/10 test)
)
# After this call:
#   X_train -> (120, 4)  y_train -> (120,)
#   X_test  -> (30,  4)  y_test  -> (30,)

print(f"\n[STEP 4] Train/Test split complete")
print(f"         Training : {X_train.shape[0]} samples")
print(f"         Test     : {X_test.shape[0]} samples")


# =============================================================================
# STEP 5: FEATURE SCALING
# =============================================================================

scaler = StandardScaler()
# Creates a StandardScaler instance (blank — hasn't learned mean/std yet).

X_train_scaled = scaler.fit_transform(X_train)
# .fit(X_train)      -> calculates mean & std for each feature from training data
# .transform(X_train) -> applies z = (x - mean) / std to every value
# Result: each feature now has mean ≈ 0 and standard deviation ≈ 1

X_test_scaled = scaler.transform(X_test)
# .transform() ONLY — applies the SAME mean/std learned from training data.
# We NEVER call .fit_transform() on test data — that would be data leakage.

print(f"\n[STEP 5] Features scaled (mean=0, std=1)")
print(f"         X_train_scaled shape: {X_train_scaled.shape}")
print(f"         X_test_scaled  shape: {X_test_scaled.shape}")


# =============================================================================
# STEP 6: BUILD THE RANDOM FOREST MODEL
# =============================================================================
#
# HOW DOES RANDOM FOREST WORK?
# ------------------------------
# A Random Forest works in two phases:
#
# TRAINING PHASE (what we do below):
#   1. Create N decision trees (N = n_estimators, default 100)
#   2. Each tree:
#      a. Gets a RANDOM SAMPLE of training rows (with replacement = "bootstrap")
#      b. At each split, only considers a RANDOM SUBSET of features
#         (this is the "random" in Random Forest)
#      c. Grows until leaves are pure or max_depth is reached
#   3. All N trees are stored in the model
#
# PREDICTION PHASE (used later):
#   1. New sample is passed through ALL N trees
#   2. Each tree votes for a class (0, 1, or 2)
#   3. The class with the MOST votes wins = final prediction
#   This is called "majority voting"
#
# WHAT MAKES IT BETTER THAN ONE DECISION TREE?
#   Each tree is trained on slightly different data and features.
#   → Trees make DIFFERENT mistakes.
#   → When you average out different mistakes, they cancel out.
#   → The ensemble is much more accurate and stable than any single tree.
#
# ANALOGY OF DECISION TREE vs RANDOM FOREST:
#   Decision Tree = asking one expert with full information
#   Random Forest = asking 100 experts, each with partial information
#                  and taking the majority vote

# ----- PARAMETER EXPLANATION -----
# Each parameter below controls a specific behavior of the algorithm.
# Understanding parameters lets you tune the model if needed.

random_forest_model = RandomForestClassifier(

    n_estimators=100,
    # n_estimators -> Number of decision trees to build
    # Default      : 100
    # Effect       : More trees = more stable accuracy, but slower training
    # Range        : Typically 50 to 500. Beyond 500, returns diminish.
    # Rule of thumb: Start with 100. Increase if results are unstable.

    criterion='gini',
    # criterion -> The measure used to evaluate split quality at each node
    # Options   : 'gini' or 'entropy'
    # 'gini'    -> Gini Impurity. Measures how often a randomly chosen element
    #              would be incorrectly classified. Faster to compute.
    #              Formula: Gini = 1 - sum(p_i^2) for each class probability p_i
    # 'entropy' -> Information Gain. Measures information gained from the split.
    #              Formula: Entropy = -sum(p_i * log2(p_i))
    # Both give similar results. 'gini' is the default and slightly faster.

    max_depth=None,
    # max_depth -> Maximum depth a single decision tree can grow
    # Default   : None (trees grow until all leaves are pure)
    # Effect    : Deeper trees can fit training data better BUT may overfit.
    #             Limiting depth forces the tree to generalize.
    # Options   : None (unlimited), or integer like 3, 5, 10
    # For Iris  : None is fine since the dataset is small and clean.
    #             In Random Forest, overfitting is already controlled by
    #             the ensemble averaging, so unlimited depth is usually OK.

    max_features='sqrt',
    # max_features -> Number of features to RANDOMLY consider at each split node
    # Default      : 'sqrt' (square root of total features)
    # Effect       : This is THE KEY parameter that makes trees "random".
    #                With 4 features: sqrt(4) = 2 features considered per split.
    # Options      :
    #   'sqrt'     -> sqrt(n_features) — default, good for classification
    #   'log2'     -> log2(n_features) — fewer features per split
    #   None       -> all features (no randomness — becomes a Bagging ensemble)
    #   integer    -> use exactly that many features
    # WHY LESS IS BETTER HERE:
    #   Forcing each tree to use fewer features means trees are more DIVERSE.
    #   Diverse trees make different errors. Their average is more accurate.

    bootstrap=True,
    # bootstrap -> Whether to use "bootstrap sampling" for each tree
    # Default   : True
    # Effect    : When True, each tree is trained on a RANDOM SAMPLE (with replacement)
    #             of the training data — not all 120 samples.
    #             ~63.2% of samples are used per tree (some are repeated).
    # 'with replacement' means: a sample CAN be picked more than once.
    # The unused ~36.8% of samples = "Out-Of-Bag (OOB)" samples.
    # These OOB samples can be used to estimate model accuracy during training
    # without needing a separate validation set.

    min_samples_split=2,
    # min_samples_split -> Minimum samples required to split a node
    # Default           : 2
    # Effect            : A node with fewer than this many samples will NOT be split.
    #                     Lower values -> more complex trees (more splits possible)
    #                     Higher values -> simpler trees, less overfitting
    # For Iris          : 2 (default) is fine. Dataset is small and clean.

    min_samples_leaf=1,
    # min_samples_leaf -> Minimum samples required to be at a leaf node
    # Default          : 1
    # Effect           : Each final leaf must contain at least this many samples.
    #                    Higher values smooth the model and reduce overfitting.
    # For Iris         : 1 (default) is appropriate.

    oob_score=True,
    # oob_score -> Whether to compute Out-Of-Bag accuracy score during training
    # Default   : False. We set it to True for a FREE validation estimate.
    # Effect    : Uses the ~36.8% of samples NOT seen by each tree (OOB samples)
    #             to evaluate that tree's performance.
    #             The OOB score is a reliable estimate of test accuracy WITHOUT
    #             needing a separate validation set!
    #             Requires bootstrap=True (which is the default).

    n_jobs=-1,
    # n_jobs -> Number of CPU cores to use for training
    # Default: 1 (single-threaded)
    # -1    -> Use ALL available CPU cores (maximum speed)
    # Effect: Trains 100 trees in parallel across all CPU cores.
    #         On a 4-core machine: ~4x faster than n_jobs=1.
    # Tip   : Always use -1 for large datasets or many estimators.

    random_state=42,
    # random_state -> Seed for the random number generator
    # Default      : None (different result every run)
    # 42           -> Fixed seed ensures IDENTICAL results every run
    # Why 42?      -> It's a widely-used convention in ML (reproducibility).
    #                 Any integer works — 0, 1, 7, 42, 100 are all valid.

    verbose=0
    # verbose -> Controls how much output is printed during training
    # Default : 0 (silent)
    # 1       -> Progress messages for each tree
    # 2       -> Even more detailed output
    # For Iris: 0 is fine (training is near-instant)
)

# Print the full model configuration
print("\n" + "=" * 65)
print("[STEP 6] RANDOM FOREST MODEL CONFIGURATION")
print("=" * 65)
print(f"\n  n_estimators   : {random_forest_model.n_estimators}")
print(f"  criterion      : '{random_forest_model.criterion}'")
print(f"  max_depth      : {random_forest_model.max_depth} (unlimited)")
print(f"  max_features   : '{random_forest_model.max_features}' -> sqrt(4) = 2 features per split")
print(f"  bootstrap      : {random_forest_model.bootstrap}")
print(f"  min_samples_split: {random_forest_model.min_samples_split}")
print(f"  min_samples_leaf : {random_forest_model.min_samples_leaf}")
print(f"  oob_score      : {random_forest_model.oob_score}")
print(f"  n_jobs         : {random_forest_model.n_jobs} (all CPU cores)")
print(f"  random_state   : {random_forest_model.random_state}")


# =============================================================================
# STEP 7: TRAIN THE MODEL
# =============================================================================
#
# .fit() is THE training step — this is where learning actually happens.
#
# What happens internally during .fit():
#   1. For each of the 100 trees (n_estimators=100):
#      a. Draw a bootstrap sample (120 rows, with replacement)
#      b. Grow the tree:
#         - At each node, randomly pick 2 features (sqrt of 4)
#         - Find the best split among those 2 features using Gini criterion
#         - Split the node into two child nodes
#         - Repeat recursively until leaves are pure (or min_samples conditions)
#      c. Store the completed tree
#   2. All 100 trees are now stored inside random_forest_model.estimators_
#
# After .fit() returns:
#   - random_forest_model.estimators_         -> list of 100 trained trees
#   - random_forest_model.oob_score_          -> out-of-bag accuracy estimate
#   - random_forest_model.feature_importances_ -> importance of each feature

print("\n" + "=" * 65)
print("[STEP 7] TRAINING THE RANDOM FOREST MODEL")
print("=" * 65)
print(f"\n  Training on {X_train_scaled.shape[0]} samples "
      f"with {X_train_scaled.shape[1]} features...")
print(f"  Building {random_forest_model.n_estimators} decision trees...")

random_forest_model.fit(X_train_scaled, y_train)
# .fit(X_train_scaled, y_train):
#   X_train_scaled -> the SCALED feature matrix (120 x 4)
#                     Using scaled data even though RF doesn't strictly require it
#                     ensures consistency with test data preprocessing
#   y_train        -> the integer labels (120,) [0s, 1s, 2s]
#
# After this line completes, the model is FULLY TRAINED.
# The word "fit" means: the model has adjusted its internal structure
# (the 100 decision trees) to best explain the training data.

print(f"  Training complete!")


# =============================================================================
# STEP 8: INSPECT THE TRAINED MODEL
# =============================================================================

print("\n" + "=" * 65)
print("[STEP 8] INSPECTING THE TRAINED MODEL")
print("=" * 65)

# 8A: Out-of-Bag Score
print(f"\n  OUT-OF-BAG (OOB) ACCURACY SCORE:")
oob_accuracy = random_forest_model.oob_score_
# oob_score_ -> estimated accuracy using OOB samples (available because oob_score=True)
# This is computed DURING training, not after — it's essentially "free" validation.
# A good OOB score means the model generalizes well even on unseen subsets.
print(f"  OOB Score : {oob_accuracy:.4f}  ({oob_accuracy * 100:.2f}%)")
print(f"  Meaning   : Estimated accuracy on unseen data (no test data used)")
print(f"  This gives us confidence in the model BEFORE we touch the test set.")

# 8B: Number of Trees Built
print(f"\n  NUMBER OF TREES BUILT:")
num_trees = len(random_forest_model.estimators_)
# .estimators_ is a list of the individual trained DecisionTreeClassifier objects
print(f"  Total trees : {num_trees}")

# 8C: One Tree as an example
sample_tree = random_forest_model.estimators_[0]
# Access the very first decision tree in the forest (index 0)
print(f"\n  SAMPLE TREE (tree #1 of {num_trees}):")
print(f"  Max depth reached     : {sample_tree.get_depth()}")
# .get_depth() -> returns the maximum depth this specific tree grew to
print(f"  Number of leaf nodes  : {sample_tree.get_n_leaves()}")
# .get_n_leaves() -> number of terminal (leaf) nodes in this tree
print(f"  Number of split nodes : {sample_tree.tree_.node_count - sample_tree.get_n_leaves()}")

# 8D: Feature Importances
# Feature importance = how much each feature REDUCED impurity across all trees.
# A feature used at the top of many trees to make important splits gets
# a HIGH importance score.
# All importances SUM to 1.0 (they are relative proportions).

print("\n  FEATURE IMPORTANCES (learned from training data):")
print(f"  {'Feature':<26} {'Importance':>12} {'Bar':>20}")
print("  " + "-" * 62)

feature_importances = random_forest_model.feature_importances_
# .feature_importances_ -> NumPy array of shape (4,)
# One importance value per feature. Values sum to 1.0.

# Zip feature names with importance values and sort from highest to lowest
importance_pairs = sorted(
    zip(feature_columns, feature_importances),  # Pair each name with its importance
    key=lambda pair: pair[1],                   # Sort by the importance value
    reverse=True                                # Highest first
)
# zip() combines two lists into pairs: [('sepal length', 0.09), ...]
# sorted() returns a new sorted list
# key=lambda pair: pair[1] -> sort by the second element (the importance score)
# reverse=True -> descending order (most important first)

for rank, (feature_name, importance) in enumerate(importance_pairs, start=1):
    # enumerate(start=1) -> gives (1, pair), (2, pair), etc. starting from 1
    bar_length = int(importance * 40)        # Scale to 40 characters max
    bar_filled = "#" * bar_length            # Filled portion of ASCII bar
    bar_empty  = "." * (40 - bar_length)    # Empty portion
    print(f"  {rank}. {feature_name:<24} {importance:>10.4f}   [{bar_filled}{bar_empty}]")

print()
top_feature = importance_pairs[0][0]
print(f"  >> Most important feature: '{top_feature}'")
print(f"     This aligns with our EDA finding that petal features")
print(f"     provide the strongest class separation in the Iris dataset.")


# =============================================================================
# STEP 9: TRAINING ACCURACY (on training data)
# =============================================================================
#
# NOTE: Training accuracy is NOT the same as test accuracy.
# A model that scores 100% on training data may have MEMORIZED it (overfit).
# We check training accuracy to confirm the model learned something,
# but TRUE performance is evaluated on the UNSEEN test set (next script).

y_train_predicted = random_forest_model.predict(X_train_scaled)
# .predict() runs X_train_scaled through all 100 trees.
# Each tree votes, majority vote wins.
# Returns an array of predicted class labels (0, 1, or 2) for each sample.

training_correct   = np.sum(y_train_predicted == y_train)
# np.sum(array) where array is boolean -> counts the True values
# y_train_predicted == y_train -> True where prediction matches true label

training_accuracy  = training_correct / len(y_train)
# Accuracy = (correct predictions) / (total predictions)

print("\n" + "=" * 65)
print("[STEP 9] TRAINING ACCURACY")
print("=" * 65)
print(f"\n  Correct predictions on training set : {training_correct} / {len(y_train)}")
print(f"  Training Accuracy                   : {training_accuracy:.4f} ({training_accuracy*100:.2f}%)")

if training_accuracy == 1.0:
    print(f"\n  NOTE: 100% training accuracy is EXPECTED for Random Forest.")
    print(f"  Decision trees with no depth limit can perfectly memorize data.")
    print(f"  The ensemble averaging makes the model generalize well anyway.")
    print(f"  What matters is TEST accuracy (evaluated in the next step).")
    print(f"  OOB Score ({oob_accuracy*100:.2f}%) is a better measure of real performance.")

# =============================================================================
# STEP 10: VISUALIZE FEATURE IMPORTANCES
# =============================================================================

print("\n" + "=" * 65)
print("[STEP 10] GENERATING FEATURE IMPORTANCE PLOT...")
print("=" * 65)

# Sort feature importances for the bar chart (lowest to highest for horizontal bar)
sorted_indices = np.argsort(feature_importances)
# np.argsort() returns the INDICES that would sort the array in ascending order.
# e.g., if feature_importances = [0.09, 0.04, 0.44, 0.43],
# then argsort = [1, 0, 3, 2] (index of smallest to largest)

sorted_features    = [feature_columns[i] for i in sorted_indices]
# List comprehension: reorder feature names by sorted indices

sorted_importances = feature_importances[sorted_indices]
# NumPy advanced indexing: reorder importance values by sorted indices

# Color bars based on importance: top 2 = green, bottom 2 = blue
bar_colors = []
for imp in sorted_importances:
    if imp >= 0.20:
        bar_colors.append('#2ECC71')   # Green for high importance
    elif imp >= 0.10:
        bar_colors.append('#F39C12')   # Orange for medium importance
    else:
        bar_colors.append('#3498DB')   # Blue for low importance

fig, ax = plt.subplots(figsize=(10, 5))

# Horizontal bar chart
bars = ax.barh(
    sorted_features,      # y-axis: feature names
    sorted_importances,   # x-axis: importance values
    color=bar_colors,
    alpha=0.88,
    edgecolor='white',
    linewidth=0.8,
    height=0.55            # Bar thickness
)
# .barh() = horizontal bar chart
# Features on y-axis, importance on x-axis
# Horizontal layout makes feature names easier to read

# Add value labels at the end of each bar
for bar, importance_val in zip(bars, sorted_importances):
    ax.text(
        importance_val + 0.005,           # x: slightly right of bar end
        bar.get_y() + bar.get_height() / 2,  # y: center of bar height
        f'{importance_val:.4f} ({importance_val*100:.1f}%)',  # Label text
        va='center', ha='left',
        fontsize=9.5, fontweight='bold', color='#2C3E50'
    )

# Add a vertical line at x=0.25 (= "equally important" line)
equal_importance = 1.0 / len(feature_columns)
# If all 4 features were equally important, each would have 25% = 0.25
ax.axvline(x=equal_importance, color='gray', linestyle='--',
           alpha=0.6, linewidth=1.2, label=f'Equal importance ({equal_importance:.2f})')

# Legend entries for color meaning
import matplotlib.patches as mpatches
legend_elements = [
    mpatches.Patch(facecolor='#2ECC71', label='High importance (>= 20%)'),
    mpatches.Patch(facecolor='#F39C12', label='Medium importance (10-20%)'),
    mpatches.Patch(facecolor='#3498DB', label='Low importance (< 10%)'),
    plt.Line2D([0], [0], color='gray', linestyle='--', label='Equal importance (25%)'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

ax.set_title(
    "Random Forest — Feature Importances\n"
    f"(Trained on {X_train_scaled.shape[0]} samples, "
    f"{random_forest_model.n_estimators} trees)",
    fontsize=13, fontweight='bold'
)
ax.set_xlabel("Importance Score (sum = 1.0)", fontsize=11)
ax.set_ylabel("Feature", fontsize=11)
ax.set_xlim(0, max(sorted_importances) * 1.35)   # Extra space for value labels
ax.grid(axis='x', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
save_plot("outputs/model_plots/01_feature_importances.png")


# =============================================================================
# STEP 11: VISUALIZE HOW MANY TREES VOTED FOR EACH CLASS (sample)
# =============================================================================

print("[STEP 11] GENERATING TREE VOTES VISUALIZATION (first 5 test samples)...")

# .predict_proba() returns the fraction of trees that voted for each class
# This works even without oob, just run it on X_test_scaled
proba_test = random_forest_model.predict_proba(X_test_scaled)
# Returns shape (30, 3):
#   30 test samples, 3 classes
#   Each row: [P(setosa), P(versicolor), P(virginica)]
#   Each row sums to 1.0

n_display = 5   # Show voting distribution for first 5 test samples

fig, axes = plt.subplots(1, n_display, figsize=(14, 4), sharey=True)
# sharey=True -> all subplots share the same y-axis scale (0 to 1)

fig.suptitle(
    f"Tree Voting Distribution for First {n_display} Test Samples\n"
    f"(fraction of {random_forest_model.n_estimators} trees voting for each class)",
    fontsize=12, fontweight='bold'
)

species_colors = ['#E74C3C', '#3498DB', '#2ECC71']   # Red, Blue, Green
short_names    = ['Setosa', 'Versicolor', 'Virginica']

y_test_pred = random_forest_model.predict(X_test_scaled)
# Get predictions for ALL test samples (used for title coloring)

for sample_idx in range(n_display):
    ax = axes[sample_idx]

    votes     = proba_test[sample_idx]
    # votes is a 1D array of 3 probabilities for this sample
    # e.g., [0.0, 0.07, 0.93] means 93% of trees voted for virginica

    predicted = y_test_pred[sample_idx]
    # predicted is the winning class index (0, 1, or 2)

    predicted_name = label_encoder.classes_[predicted]
    # Convert index back to species name for the title

    bars = ax.bar(
        short_names,      # x-axis: species names
        votes,            # y-axis: fraction of trees voting for each class
        color=species_colors,
        alpha=0.80,
        edgecolor='white',
        linewidth=0.8,
        width=0.6
    )

    # Add percentage labels on top of each bar
    for bar, vote_fraction in zip(bars, votes):
        if vote_fraction > 0.01:   # Only label if bar is visible
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f'{vote_fraction * 100:.0f}%',
                ha='center', va='bottom', fontsize=8, fontweight='bold'
            )

    # Color the subplot title: green if confident, orange if uncertain
    confidence = max(votes)
    # confidence = the fraction of trees that agreed on one class
    title_color = '#1E8449' if confidence >= 0.8 else '#E67E22'

    ax.set_title(
        f"Sample #{sample_idx + 1}\nPredicted: {predicted_name}",
        fontsize=9, fontweight='bold', color=title_color
    )
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Vote Fraction" if sample_idx == 0 else "", fontsize=8)
    ax.tick_params(axis='x', rotation=30, labelsize=7)
    ax.grid(axis='y', alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
save_plot("outputs/model_plots/02_tree_voting.png")


# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 65)
print("MODEL TRAINING COMPLETE — SUMMARY")
print("=" * 65)
print(f"""
  MODEL TYPE      : RandomForestClassifier
  TREES BUILT     : {len(random_forest_model.estimators_)}
  CRITERION       : '{random_forest_model.criterion}' (Gini impurity)
  MAX FEATURES    : '{random_forest_model.max_features}' -> sqrt(4) = 2 per split
  BOOTSTRAP       : {random_forest_model.bootstrap}
  OOB SCORE       : {oob_accuracy:.4f} ({oob_accuracy * 100:.2f}%)
  TRAINING ACC.   : {training_accuracy:.4f} ({training_accuracy * 100:.2f}%)

  TRAINING DATA   : {X_train_scaled.shape[0]} samples x {X_train_scaled.shape[1]} features
  TEST DATA       : {X_test_scaled.shape[0]} samples (held back, NOT seen yet)

  FEATURE IMPORTANCES (ranked):
""")

for rank, (name, imp) in enumerate(importance_pairs, 1):
    print(f"   {rank}. {name:<26} {imp:.4f} ({imp*100:.1f}%)")

print(f"""
  KEY INSIGHTS:
  - Petal features carry ~88% of classification power
  - Sepal features carry only ~12%
  - This confirms our EDA findings from the pairplot and boxplots
  - The model is TRAINED and ready for evaluation on the test set

  PLOTS SAVED:
  - outputs/model_plots/01_feature_importances.png
  - outputs/model_plots/02_tree_voting.png
""")

print("[OK] Model training complete! Ready for evaluation on the test set.")
print("     NOTE: Test set has NOT been used for training or tuning.")
