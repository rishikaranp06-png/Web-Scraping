# =============================================================================
# FILE: predict_iris.py
# PURPOSE: Use the trained Random Forest model to make predictions on the
#          test dataset, then compare Actual vs Predicted labels in a DataFrame
# =============================================================================
#
# WHAT IS PREDICTION?
# --------------------
# After training, the model has learned patterns from 120 training samples.
# Now we pass it 30 NEW samples it has NEVER seen (the test set).
# The model will output its best guess (class label) for each sample.
#
# WHAT DOES .predict() DO INTERNALLY?
# -------------------------------------
# For each test sample, all 100 trees in the Random Forest:
#   1. Receive the 4 scaled feature values
#   2. Walk down their branches (making left/right decisions at each node)
#   3. Reach a leaf node and cast a vote for one class (0, 1, or 2)
# The class that receives the MOST votes across all 100 trees wins.
# That majority vote = the final prediction for that sample.
#
# =============================================================================

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------

from sklearn import datasets
# Provides access to the built-in Iris dataset.

from sklearn.model_selection import train_test_split
# Splits the dataset into training and test sets.

from sklearn.preprocessing import LabelEncoder, StandardScaler
# LabelEncoder  -> converts text species names to integers (0, 1, 2)
# StandardScaler -> scales features to mean=0, std=1

from sklearn.ensemble import RandomForestClassifier
# The Random Forest model we trained in the previous step.

import pandas as pd    # For building and displaying the comparison DataFrame
import numpy as np     # For numerical operations on arrays

import matplotlib
matplotlib.use("Agg")              # Non-interactive backend (saves to file)
import matplotlib.pyplot as plt    # For creating plots
import seaborn as sns              # For beautiful statistical visualizations

import os
os.makedirs("outputs/prediction_plots", exist_ok=True)

def save_plot(path):
    """Save the current figure to disk and close it."""
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [SAVED] {path}")


print("=" * 65)
print("RANDOM FOREST — PREDICTIONS ON TEST DATASET")
print("=" * 65)


# =============================================================================
# STEP 1-5: REPRODUCE THE FULL PIPELINE
# =============================================================================
# We rebuild the exact same pipeline (load → encode → split → scale → train)
# so this script is fully self-contained.
# This guarantees we use the IDENTICAL model and the IDENTICAL test set.

# --- Load ---
iris_bunch = datasets.load_iris()
iris_df = pd.DataFrame(
    data=iris_bunch.data,
    columns=iris_bunch.feature_names
)
iris_df['species'] = [
    iris_bunch.target_names[code] for code in iris_bunch.target
]
feature_columns = list(iris_bunch.feature_names)

# --- Separate X and y ---
X = iris_df[feature_columns]
y = iris_df['species']

# --- Encode labels ---
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
# 'setosa'->0, 'versicolor'->1, 'virginica'->2

# --- Train/Test split (same random_state=42 ensures same split every time) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# --- Scale features ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
# fit on train only, transform both — same rule as before

# --- Train the model ---
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    criterion='gini',
    max_features='sqrt',
    bootstrap=True,
    oob_score=True,
    n_jobs=-1,
    random_state=42
)
random_forest_model.fit(X_train_scaled, y_train)
# .fit() trains the model on the 120 scaled training samples

print("\n[PIPELINE] Data loaded, preprocessed, and model trained.")
print(f"           Training samples : {X_train_scaled.shape[0]}")
print(f"           Test samples     : {X_test_scaled.shape[0]}")
print(f"           OOB Score        : {random_forest_model.oob_score_*100:.2f}%")


# =============================================================================
# STEP 6: MAKE PREDICTIONS ON THE TEST SET
# =============================================================================

print("\n" + "=" * 65)
print("[STEP 6] MAKING PREDICTIONS ON THE TEST SET")
print("=" * 65)

# -------------------------------------------------------
# 6A: Predict the CLASS LABEL for each test sample
# -------------------------------------------------------
y_predicted = random_forest_model.predict(X_test_scaled)
# .predict(X_test_scaled):
#   - Takes the 30 test samples (each has 4 scaled features)
#   - Passes each sample through all 100 trained trees
#   - Each tree casts a vote for a class (0, 1, or 2)
#   - The class with the MOST votes (majority) is selected
#   - Returns a NumPy array of shape (30,) containing integer labels
#
# Example output: [0, 2, 1, 1, 0, 1, 0, 0, 2, 1, ...]
# Each number = predicted species:  0=setosa, 1=versicolor, 2=virginica

print(f"\n  Raw predicted labels (integers):")
print(f"  {y_predicted}")
print(f"\n  True test labels (integers):")
print(f"  {y_test}")

# -------------------------------------------------------
# 6B: Predict CLASS PROBABILITIES for each test sample
# -------------------------------------------------------
y_probabilities = random_forest_model.predict_proba(X_test_scaled)
# .predict_proba(X_test_scaled):
#   - Also passes each test sample through all 100 trees
#   - Instead of just the winner, it counts what FRACTION of trees
#     voted for each class
#   - Returns a 2D NumPy array of shape (30, 3):
#       30 rows = 30 test samples
#        3 cols = probability for [setosa, versicolor, virginica]
#   - Each row sums to exactly 1.0 (100% of trees distributed across classes)
#
# Example row: [0.0, 0.07, 0.93]
# Means: 0% voted setosa, 7% voted versicolor, 93% voted virginica

print(f"\n  Probability array shape: {y_probabilities.shape}")
print(f"  First 3 rows of probabilities:")
print(f"  (columns = [setosa, versicolor, virginica])")
for i in range(3):
    probs = y_probabilities[i]
    print(f"    Sample {i+1}: setosa={probs[0]:.2f}, "
          f"versicolor={probs[1]:.2f}, virginica={probs[2]:.2f}  "
          f"(confidence={max(probs)*100:.0f}%)")

# -------------------------------------------------------
# 6C: Convert predicted integers back to species names
# -------------------------------------------------------
y_predicted_names = label_encoder.inverse_transform(y_predicted)
# label_encoder.inverse_transform():
#   - Does the REVERSE of what label_encoder.transform() did
#   - Converts integers BACK to their original text labels
#   - 0->'setosa', 1->'versicolor', 2->'virginica'
#   - Returns a NumPy array of species name strings
#
# We need this so our comparison DataFrame shows readable names.

y_test_names = label_encoder.inverse_transform(y_test)
# Do the same for y_test (the true labels) so both are text strings

print(f"\n  Predicted species names (first 10):")
print(f"  {y_predicted_names[:10]}")
print(f"\n  Actual species names (first 10):")
print(f"  {y_test_names[:10]}")


# =============================================================================
# STEP 7: BUILD THE COMPARISON DATAFRAME
# =============================================================================
#
# A comparison DataFrame puts actual and predicted labels side by side.
# This is the most intuitive way to inspect model predictions.
# We also add:
#   - The original feature values (what the model saw)
#   - Confidence scores (how certain the model was)
#   - A Correct/Wrong column (instant visual check)

print("\n" + "=" * 65)
print("[STEP 7] BUILDING ACTUAL vs PREDICTED COMPARISON DATAFRAME")
print("=" * 65)

# -------------------------------------------------------
# 7A: Start with the original (unscaled) test feature values
# -------------------------------------------------------
comparison_df = X_test.copy().reset_index(drop=True)
# X_test           -> the original (unscaled) test features DataFrame
# .copy()          -> creates an independent copy (changes won't affect X_test)
# .reset_index(drop=True) -> resets row numbers to 0, 1, 2, ... 29
#                            (original indices from the random split may be
#                             non-sequential like 47, 3, 112, etc.)
# drop=True        -> discards the old index (don't add it as a column)

# -------------------------------------------------------
# 7B: Add the actual (true) species column
# -------------------------------------------------------
comparison_df['Actual Species'] = y_test_names
# Creates a new column 'Actual Species' and fills it with the true species names.
# pandas automatically aligns by index position (row 0 gets y_test_names[0], etc.)

# -------------------------------------------------------
# 7C: Add the predicted species column
# -------------------------------------------------------
comparison_df['Predicted Species'] = y_predicted_names
# Creates a new column 'Predicted Species' with the model's predictions.

# -------------------------------------------------------
# 7D: Add a Correct/Wrong column
# -------------------------------------------------------
comparison_df['Correct?'] = comparison_df['Actual Species'] == comparison_df['Predicted Species']
# Element-wise comparison: True if prediction matches actual, False otherwise.
# comparison_df['Actual Species'] == comparison_df['Predicted Species']
# This creates a boolean Series: [True, True, False, True, ...]
# We store it as a new column 'Correct?' in the DataFrame.

# -------------------------------------------------------
# 7E: Add confidence score (probability of the predicted class)
# -------------------------------------------------------
confidence_scores = [
    y_probabilities[sample_idx][y_predicted[sample_idx]]
    # For each sample:
    #   y_probabilities[sample_idx] -> the 3 class probabilities for that sample
    #   [y_predicted[sample_idx]]   -> select only the probability for the
    #                                  PREDICTED class (the winning class)
    for sample_idx in range(len(y_predicted))
    # Loop over all 30 test samples
]
# confidence_scores is now a list of 30 float values like [1.0, 0.87, 0.81, ...]
# Each value = what fraction of trees agreed on the winning class

comparison_df['Confidence'] = [f"{score * 100:.1f}%" for score in confidence_scores]
# f"{score * 100:.1f}%" converts 0.93 -> "93.0%"
# We store confidence as a formatted string column for display purposes

# -------------------------------------------------------
# 7F: Add a sample number column (for easy reference)
# -------------------------------------------------------
comparison_df.insert(0, 'Sample #', range(1, len(comparison_df) + 1))
# .insert(position, column_name, values):
#   position=0     -> insert as the FIRST (leftmost) column
#   'Sample #'     -> the new column name
#   range(1, 31)   -> values 1, 2, 3, ..., 30
# This gives us a clean 1-based sample number for readability

# -------------------------------------------------------
# 7G: Display the full comparison DataFrame
# -------------------------------------------------------
print(f"\n  FULL COMPARISON TABLE (30 test samples):")
print(f"  (True = correct prediction, False = wrong prediction)")
print()

# Set display options for cleaner output
pd.set_option('display.max_columns', None)    # Show ALL columns
pd.set_option('display.width', 120)           # Allow wide output
pd.set_option('display.colheader_justify', 'center')  # Center column headers

# Print each row with formatting
print(f"  {'#':>3}  {'Actual':<16}  {'Predicted':<16}  {'Confidence':>11}  {'Correct?':>9}")
print("  " + "-" * 63)

for _, row in comparison_df.iterrows():
    # .iterrows() -> iterates over DataFrame rows one at a time
    # _ -> we don't need the index (underscore = throwaway variable)
    # row -> a pandas Series representing one row

    correct_marker = "[OK]" if row['Correct?'] else "[X] "
    # Conditional expression: if True -> "[OK]", if False -> "[X] "
    # This makes correct/incorrect predictions immediately obvious

    print(f"  {int(row['Sample #']):>3}  "
          f"{row['Actual Species']:<16}  "
          f"{row['Predicted Species']:<16}  "
          f"{row['Confidence']:>11}  "
          f"  {correct_marker}")
    # f-string formatting:
    #   :>3   -> right-align in 3 chars
    #   :<16  -> left-align in 16 chars (species names fit nicely)
    #   :>11  -> right-align confidence percentage


# =============================================================================
# STEP 8: SUMMARY STATISTICS FROM THE COMPARISON DATAFRAME
# =============================================================================

print("\n" + "=" * 65)
print("[STEP 8] PREDICTION SUMMARY")
print("=" * 65)

total_samples     = len(comparison_df)
# len() on a DataFrame gives the number of rows = number of test samples

correct_count     = comparison_df['Correct?'].sum()
# .sum() on a boolean column = count of True values (True = 1, False = 0)
# This counts how many predictions were correct

wrong_count       = total_samples - correct_count
# Simple subtraction to find the number of wrong predictions

accuracy          = correct_count / total_samples
# Accuracy = (correct predictions) / (total predictions)
# A fraction between 0.0 and 1.0

print(f"\n  Total test samples  : {total_samples}")
print(f"  Correct predictions : {correct_count}  ({accuracy*100:.2f}%)")
print(f"  Wrong predictions   : {wrong_count}  ({wrong_count/total_samples*100:.2f}%)")

# Show wrong predictions specifically
wrong_df = comparison_df[comparison_df['Correct?'] == False]
# comparison_df['Correct?'] == False -> boolean mask: True where prediction was WRONG
# comparison_df[mask]                -> filters DataFrame to only wrong rows

if len(wrong_df) == 0:
    print(f"\n  Perfect score! All {total_samples} predictions were correct.")
else:
    print(f"\n  Wrong predictions (detailed):")
    print(f"  {'#':>4}  {'Actual':<16}  {'Predicted':<16}  {'Confidence':>11}")
    print("  " + "-" * 55)
    for _, row in wrong_df.iterrows():
        print(f"  {int(row['Sample #']):>4}  "
              f"{row['Actual Species']:<16}  "
              f"{row['Predicted Species']:<16}  "
              f"{row['Confidence']:>11}")

# Per-species accuracy
print(f"\n  PER-SPECIES ACCURACY:")
print(f"  {'Species':<16}  {'Correct':>8}  {'Total':>6}  {'Accuracy':>10}")
print("  " + "-" * 48)

for species_name in label_encoder.classes_:
    # Filter comparison_df to only rows where Actual = this species
    species_mask    = comparison_df['Actual Species'] == species_name
    species_subset  = comparison_df[species_mask]
    # species_mask   -> boolean Series (True where actual matches species_name)
    # species_subset -> filtered DataFrame for this species only

    species_total   = len(species_subset)
    species_correct = species_subset['Correct?'].sum()
    species_acc     = species_correct / species_total if species_total > 0 else 0

    bar_len = int(species_acc * 20)
    bar = "#" * bar_len + "." * (20 - bar_len)

    print(f"  {species_name:<16}  {species_correct:>8}  {species_total:>6}  "
          f"  {species_acc*100:>6.1f}%  [{bar}]")

# Average confidence for correct vs wrong predictions
correct_confidences = [
    float(row['Confidence'].replace('%', '')) / 100
    for _, row in comparison_df[comparison_df['Correct?'] == True].iterrows()
]
# List comprehension:
#   row['Confidence'].replace('%', '') -> removes the % sign: "93.0%" -> "93.0"
#   float(...)                         -> converts string to float: 0.93
#   / 100                              -> converts percentage to fraction: 0.93

if correct_confidences:
    avg_correct_confidence = sum(correct_confidences) / len(correct_confidences)
    print(f"\n  Average confidence (correct predictions)  : "
          f"{avg_correct_confidence*100:.1f}%")

if wrong_count > 0:
    wrong_confidences = [
        float(row['Confidence'].replace('%', '')) / 100
        for _, row in comparison_df[comparison_df['Correct?'] == False].iterrows()
    ]
    avg_wrong_confidence = sum(wrong_confidences) / len(wrong_confidences)
    print(f"  Average confidence (wrong predictions)    : "
          f"{avg_wrong_confidence*100:.1f}%")
    print(f"  (Lower confidence on wrong predictions = model was uncertain on hard cases)")


# =============================================================================
# STEP 9: VISUALIZATION — ACTUAL vs PREDICTED HEATMAP
# =============================================================================

print("\n" + "=" * 65)
print("[STEP 9] GENERATING ACTUAL vs PREDICTED HEATMAP...")
print("=" * 65)

# Build a 3x3 count matrix: rows=actual, cols=predicted
species_names  = list(label_encoder.classes_)
# ['setosa', 'versicolor', 'virginica']

count_matrix = np.zeros((3, 3), dtype=int)
# np.zeros((3,3), dtype=int) -> creates a 3x3 grid of zeros
# Rows = Actual species (0=setosa, 1=versicolor, 2=virginica)
# Cols = Predicted species
# count_matrix[i][j] = number of samples where actual=i AND predicted=j
# Diagonal = correct predictions. Off-diagonal = mistakes.

for actual_code, predicted_code in zip(y_test, y_predicted):
    count_matrix[actual_code][predicted_code] += 1
# zip(y_test, y_predicted) -> pairs (actual, predicted) for each sample
# For each pair, increment the corresponding cell in the count matrix

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    "Actual vs Predicted Species — Random Forest (Test Set)",
    fontsize=14, fontweight='bold'
)

# --- LEFT: Count Heatmap ---
ax_left = axes[0]
sns.heatmap(
    count_matrix,
    annot=True,               # Show the number inside each cell
    fmt='d',                  # Format as integer (no decimal)
    cmap='Blues',             # Blue color scale (deeper = more samples)
    xticklabels=species_names,
    yticklabels=species_names,
    linewidths=0.8,
    linecolor='white',
    ax=ax_left,
    cbar=True,
    annot_kws={"size": 16, "weight": "bold"}
)
ax_left.set_title("Prediction Count Matrix\n(Row=Actual, Col=Predicted)",
                  fontsize=11, fontweight='bold')
ax_left.set_xlabel("Predicted Species", fontsize=10)
ax_left.set_ylabel("Actual Species",    fontsize=10)
ax_left.tick_params(axis='x', rotation=15)
ax_left.tick_params(axis='y', rotation=0)

# --- RIGHT: Correct vs Wrong bar chart per species ---
ax_right = axes[1]

correct_per_species = []
wrong_per_species   = []

for code in range(3):
    correct_count_sp = count_matrix[code][code]
    # Diagonal entry = correct predictions for this species
    wrong_count_sp   = sum(count_matrix[code]) - correct_count_sp
    # Total for this row - diagonal = wrong predictions
    correct_per_species.append(correct_count_sp)
    wrong_per_species.append(wrong_count_sp)

x_positions = np.arange(len(species_names))
# np.arange(3) -> [0, 1, 2] — positions on the x-axis for each species group

bar_width = 0.35   # Width of each individual bar

bars_correct = ax_right.bar(
    x_positions - bar_width / 2,  # Shift left by half a bar width
    correct_per_species,
    width=bar_width,
    label='Correct',
    color='#2ECC71',     # Green for correct
    alpha=0.88,
    edgecolor='white'
)
bars_wrong = ax_right.bar(
    x_positions + bar_width / 2,  # Shift right by half a bar width
    wrong_per_species,
    width=bar_width,
    label='Wrong',
    color='#E74C3C',     # Red for wrong
    alpha=0.88,
    edgecolor='white'
)
# Placing bars side by side:
# - Correct bars shifted LEFT by half-width
# - Wrong bars shifted RIGHT by half-width
# This prevents them from overlapping

# Add value labels on top of each bar
for bars in [bars_correct, bars_wrong]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax_right.text(
                bar.get_x() + bar.get_width() / 2,   # x = center of bar
                bar.get_height() + 0.1,              # y = just above bar
                str(int(height)),
                ha='center', va='bottom',
                fontsize=12, fontweight='bold'
            )

ax_right.set_title(
    "Correct vs Wrong Predictions\nper Species",
    fontsize=11, fontweight='bold'
)
ax_right.set_xlabel("Species", fontsize=10)
ax_right.set_ylabel("Number of Samples", fontsize=10)
ax_right.set_xticks(x_positions)
ax_right.set_xticklabels(species_names, fontsize=10)
ax_right.set_ylim(0, 13)    # Slightly above max (10 per species + label room)
ax_right.legend(fontsize=10)
ax_right.grid(axis='y', alpha=0.3)
ax_right.spines['top'].set_visible(False)
ax_right.spines['right'].set_visible(False)

plt.tight_layout()
save_plot("outputs/prediction_plots/01_actual_vs_predicted.png")


# =============================================================================
# STEP 10: CONFIDENCE DISTRIBUTION PLOT
# =============================================================================

print("[STEP 10] GENERATING CONFIDENCE DISTRIBUTION PLOT...")

# Extract raw confidence values (0.0 to 1.0) for all 30 predictions
all_confidence_vals = [
    y_probabilities[i][y_predicted[i]]    # prob of predicted class for sample i
    for i in range(len(y_predicted))
]
# y_probabilities[i]         -> array of 3 probabilities for sample i
# [y_predicted[i]]           -> index with predicted class → gets that class's prob

correct_confs = [
    all_confidence_vals[i]
    for i in range(len(y_predicted))
    if y_predicted[i] == y_test[i]    # Only include correct predictions
]
wrong_confs = [
    all_confidence_vals[i]
    for i in range(len(y_predicted))
    if y_predicted[i] != y_test[i]    # Only include wrong predictions
]

fig, ax = plt.subplots(figsize=(10, 5))

# Plot correct prediction confidences
ax.scatter(
    range(1, len(correct_confs) + 1),   # x = sample index
    [c * 100 for c in correct_confs],   # y = confidence as percentage
    color='#2ECC71', s=120, zorder=3,
    label=f'Correct ({len(correct_confs)} predictions)',
    edgecolor='white', linewidth=0.8
)
# .scatter() draws individual dots
# s=120 -> dot size
# zorder=3 -> draw on top of other elements

if wrong_confs:
    ax.scatter(
        range(len(correct_confs) + 1, len(all_confidence_vals) + 1),
        [c * 100 for c in wrong_confs],
        color='#E74C3C', s=120, zorder=3,
        label=f'Wrong ({len(wrong_confs)} predictions)',
        edgecolor='white', linewidth=0.8,
        marker='X'   # X marker to visually differentiate wrong predictions
    )

# Horizontal reference lines
ax.axhline(y=100, color='#2ECC71', linestyle='--', alpha=0.4, linewidth=1)
ax.axhline(y=50,  color='gray',    linestyle='--', alpha=0.4, linewidth=1,
           label='50% confidence (random guess)')
# axhline() draws a horizontal line across the entire plot
# y=100 -> top reference line (perfect confidence)
# y=50  -> random guess threshold (3 classes -> 33% random, 50% is low but not random)

ax.set_title(
    "Model Confidence for Each Prediction\n"
    f"(Test Set — {len(y_predicted)} samples)",
    fontsize=13, fontweight='bold'
)
ax.set_xlabel("Prediction Index", fontsize=11)
ax.set_ylabel("Confidence (%)", fontsize=11)
ax.set_ylim(0, 115)
ax.set_xlim(0, len(y_predicted) + 2)
ax.legend(fontsize=10)
ax.grid(alpha=0.2)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
save_plot("outputs/prediction_plots/02_confidence_distribution.png")


# =============================================================================
# STEP 11: SHOW FINAL COMPARISON DATAFRAME (clean version)
# =============================================================================

print("\n" + "=" * 65)
print("[STEP 11] CLEAN COMPARISON DATAFRAME")
print("=" * 65)

# Create a compact, display-friendly version with key columns only
display_df = pd.DataFrame({
    'Sample #':          comparison_df['Sample #'],
    'Sepal L (cm)':      comparison_df['sepal length (cm)'].round(1),
    'Sepal W (cm)':      comparison_df['sepal width (cm)'].round(1),
    'Petal L (cm)':      comparison_df['petal length (cm)'].round(1),
    'Petal W (cm)':      comparison_df['petal width (cm)'].round(1),
    'Actual':            comparison_df['Actual Species'],
    'Predicted':         comparison_df['Predicted Species'],
    'Confidence':        comparison_df['Confidence'],
    'Result':            comparison_df['Correct?'].map({True: '[OK]', False: '[X]'})
    # .map() replaces values using a dictionary:
    #   True -> '[OK]'
    #   False -> '[X]'
})

print(f"\n{display_df.to_string(index=False)}")
# .to_string(index=False) -> prints the DataFrame as a clean text table
#                            without the default pandas row index numbers


# =============================================================================
# FINAL SUMMARY
# =============================================================================

total         = len(y_predicted)
correct_final = int((comparison_df['Correct?']).sum())
accuracy_final = correct_final / total

print("\n" + "=" * 65)
print("PREDICTION COMPLETE — FINAL SUMMARY")
print("=" * 65)
print(f"""
  MODEL             : RandomForestClassifier (100 trees)
  TEST SAMPLES      : {total}
  CORRECT           : {correct_final} ({accuracy_final*100:.2f}%)
  WRONG             : {total - correct_final} ({(total-correct_final)/total*100:.2f}%)

  HOW PREDICTION WORKS:
  1. .predict(X_test_scaled)
     -> Each of 100 trees votes for a class
     -> Majority vote = final predicted label (integer 0, 1, or 2)

  2. .predict_proba(X_test_scaled)
     -> Returns the fraction of trees that voted for each class
     -> Higher fraction = higher model confidence in that prediction

  3. label_encoder.inverse_transform(y_predicted)
     -> Converts integer predictions back to readable species names
     -> 0->'setosa', 1->'versicolor', 2->'virginica'

  PLOTS SAVED:
  - outputs/prediction_plots/01_actual_vs_predicted.png
  - outputs/prediction_plots/02_confidence_distribution.png
""")

print("[OK] Predictions complete! Ready to move to formal model evaluation.")
print("     (accuracy, precision, recall, F1-score, confusion matrix)")
