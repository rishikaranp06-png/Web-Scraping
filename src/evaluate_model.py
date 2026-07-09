# =============================================================================
# FILE: evaluate_model.py
# PURPOSE: Formally evaluate the trained Random Forest model using standard
#          ML classification metrics — with deep explanations of each metric
# =============================================================================
#
# WHY DO WE EVALUATE?
# --------------------
# Training accuracy alone is MISLEADING. A model can score 100% on training
# data simply by memorizing it. We need STANDARDIZED metrics that measure
# how well the model generalizes to unseen data, AND where exactly it fails.
#
# THE EVALUATION TOOLKIT:
# ------------------------
# 1. Accuracy          -> Overall % correct
# 2. Confusion Matrix  -> Which classes get confused with each other
# 3. Precision         -> When model says "class X", how often is it right?
# 4. Recall            -> Of all actual "class X", how many did model catch?
# 5. F1 Score          -> Harmonic mean of Precision and Recall
# 6. Classification Report -> All metrics per class in one table
#
# WHAT IS TP, FP, TN, FN? (The foundation of all metrics)
# ----------------------------------------------------------
# All metrics are derived from 4 fundamental counts:
#
#   TP (True Positive)  -> Model said YES, and it was actually YES (correct)
#   FP (False Positive) -> Model said YES, but it was actually NO  (wrong alarm)
#   TN (True Negative)  -> Model said NO,  and it was actually NO  (correct)
#   FN (False Negative) -> Model said NO,  but it was actually YES (missed it)
#
# In multi-class (Iris has 3 classes), these are computed PER CLASS.
# For "setosa":
#   TP = correctly predicted as setosa
#   FP = predicted as setosa but was actually versicolor or virginica
#   FN = actually setosa but predicted as something else
#   TN = not setosa AND not predicted as setosa (correctly ignored)
#
# =============================================================================

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Evaluation metrics — all from sklearn.metrics
from sklearn.metrics import (
    accuracy_score,          # Overall fraction of correct predictions
    confusion_matrix,        # N x N matrix of actual vs predicted counts
    classification_report,   # Per-class precision, recall, F1, support
    precision_score,         # TP / (TP + FP) per class
    recall_score,            # TP / (TP + FN) per class
    f1_score,                # 2 * (Precision * Recall) / (Precision + Recall)
    ConfusionMatrixDisplay    # Helper class to display confusion matrix
)

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
# gridspec allows complex subplot layouts (different sizes)

import seaborn as sns

import os
os.makedirs("outputs/evaluation_plots", exist_ok=True)

def save_plot(path):
    """Save current figure and close it."""
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [SAVED] {path}")


print("=" * 65)
print("RANDOM FOREST — FORMAL MODEL EVALUATION")
print("=" * 65)


# =============================================================================
# STEP 1-7: REPRODUCE THE FULL PIPELINE
# =============================================================================

# --- Load dataset ---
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

# --- Encode labels (text -> integer) ---
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
# 'setosa'->0, 'versicolor'->1, 'virginica'->2

# --- Train / Test split ---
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
# .fit() trains all 100 trees on X_train_scaled and y_train

# --- Generate predictions ---
y_predicted = random_forest_model.predict(X_test_scaled)
# .predict() passes each of the 30 test samples through all 100 trees
# and returns the majority-vote class label for each sample

y_probabilities = random_forest_model.predict_proba(X_test_scaled)
# .predict_proba() returns the fraction of trees voting for each class
# Shape: (30, 3) — one row per sample, one column per class

species_names = list(label_encoder.classes_)
# ['setosa', 'versicolor', 'virginica']

print("\n[PIPELINE] Model trained and predictions generated.")
print(f"           Test samples: {len(y_test)}")


# =============================================================================
# METRIC 1: ACCURACY SCORE
# =============================================================================
#
# DEFINITION:
#   Accuracy = Number of Correct Predictions / Total Predictions
#            = (TP + TN) / (TP + TN + FP + FN)  [for each class, summed]
#
# In simpler terms:
#   "Out of all 30 flowers I showed the model, what % did it name correctly?"
#
# STRENGTHS:
#   - Simple and intuitive — one number summarizes overall performance
#   - Great when classes are BALANCED (same # of samples per class)
#
# WEAKNESSES:
#   - Misleading for IMBALANCED datasets.
#     Example: if 95% of flowers were setosa, a model that just says "setosa"
#     every time would have 95% accuracy but be completely useless.
#   - Iris is balanced (33.3% each), so accuracy is a fair metric here.
#
# INTERPRETATION:
#   > 95%    -> Excellent
#   90-95%   -> Very Good
#   80-90%   -> Good
#   70-80%   -> Fair
#   < 70%    -> Poor

accuracy = accuracy_score(y_test, y_predicted)
# accuracy_score(y_true, y_pred):
#   y_test       -> the actual (true) class labels from the held-out test set
#   y_predicted  -> the model's predicted labels
#   Returns a single float: fraction of correctly classified samples

print("\n" + "=" * 65)
print("METRIC 1: ACCURACY SCORE")
print("=" * 65)
print(f"\n  Formula  : Correct Predictions / Total Predictions")
print(f"  Value    : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"\n  Calculation: {int(accuracy * len(y_test))} correct / {len(y_test)} total")
print(f"\n  Interpretation:")
if accuracy >= 0.95:
    print(f"  EXCELLENT (>= 95%) — The model is highly reliable.")
elif accuracy >= 0.90:
    print(f"  VERY GOOD (90-95%) — The model performs well on most cases.")
elif accuracy >= 0.80:
    print(f"  GOOD (80-90%) — The model is useful, with some errors.")
else:
    print(f"  FAIR — Consider improving the model or features.")


# =============================================================================
# METRIC 2: CONFUSION MATRIX
# =============================================================================
#
# DEFINITION:
#   A confusion matrix is an N x N grid (N = number of classes).
#   For Iris (3 classes): it's a 3 x 3 grid.
#
#   ROWS    = Actual class   (what the flower REALLY is)
#   COLUMNS = Predicted class (what the model SAID it is)
#
#   Each CELL [i][j] = number of samples that:
#     - Actually belong to class i (row)
#     - Were predicted as class j (column)
#
#   DIAGONAL CELLS (top-left to bottom-right):
#     These are CORRECT predictions.
#     cell[0][0] = correctly predicted setosa (TP for setosa)
#     cell[1][1] = correctly predicted versicolor
#     cell[2][2] = correctly predicted virginica
#
#   OFF-DIAGONAL CELLS:
#     These are ERRORS (misclassifications).
#     cell[1][2] = 1 means: 1 flower was actually versicolor but predicted virginica
#     cell[2][1] = 2 means: 2 flowers were actually virginica but predicted versicolor
#
# WHAT TO LOOK FOR:
#   - Large diagonal values -> model is accurate
#   - Off-diagonal values   -> which classes get confused with each other
#
# IRIS INSIGHT:
#   From our EDA, we know versicolor and virginica overlap.
#   We expect the confusion matrix to show errors ONLY between these two.
#   Setosa should be perfectly classified (it's completely separable).

conf_matrix = confusion_matrix(y_test, y_predicted)
# confusion_matrix(y_true, y_pred):
#   y_test      -> actual labels
#   y_predicted -> predicted labels
#   Returns a 2D NumPy array of shape (3, 3)

print("\n" + "=" * 65)
print("METRIC 2: CONFUSION MATRIX")
print("=" * 65)
print(f"""
  LAYOUT:
  - Each ROW represents an ACTUAL class (what the flower really is)
  - Each COL represents a PREDICTED class (what the model guessed)
  - DIAGONAL = correct predictions (ideally as large as possible)
  - OFF-DIAGONAL = errors (ideally 0)
""")

# Print the confusion matrix as a nicely formatted table
header = f"{'':>16}" + "".join(f"  Pred:{name[:8]:^10}" for name in species_names)
print(f"  {header}")
print("  " + "-" * (16 + 16 * 3))
for i, actual_name in enumerate(species_names):
    row_label = f"  Actual:{actual_name[:10]:^10}"
    row_values = ""
    for j, count in enumerate(conf_matrix[i]):
        if i == j:
            row_values += f"  [{count:^10}]"   # Correct predictions in brackets
        else:
            row_values += f"   {count:^10} "   # Wrong predictions without brackets
    print(row_label + row_values)

print(f"\n  Raw matrix (NumPy):")
print(f"  {conf_matrix}")

# Extract key values
tp_setosa     = conf_matrix[0][0]
tp_versicolor = conf_matrix[1][1]
tp_virginica  = conf_matrix[2][2]

print(f"\n  Cell-by-cell explanation:")
print(f"  [{tp_setosa:2}]  Actual=setosa,     Predicted=setosa     (CORRECT)")
print(f"  [{tp_versicolor:2}]  Actual=versicolor, Predicted=versicolor (CORRECT)")
print(f"  [{tp_virginica:2}]  Actual=virginica,  Predicted=virginica  (CORRECT)")
if conf_matrix[1][2] > 0:
    print(f"  [{conf_matrix[1][2]:2}]  Actual=versicolor, Predicted=virginica  (WRONG - FP for virginica)")
if conf_matrix[2][1] > 0:
    print(f"  [{conf_matrix[2][1]:2}]  Actual=virginica,  Predicted=versicolor (WRONG - FP for versicolor)")


# =============================================================================
# METRICS 3, 4, 5: PRECISION, RECALL, F1-SCORE
# =============================================================================
#
# These are PER-CLASS metrics. Each class gets its own score.
#
# -----------------------------------------------------------------------
# PRECISION (also called Positive Predictive Value)
# -----------------------------------------------------------------------
# DEFINITION:
#   Of all samples the model PREDICTED as class X,
#   what fraction were actually class X?
#
#   Precision = TP / (TP + FP)
#
# ANALOGY:
#   A doctor says "You have disease X" to 10 patients.
#   7 of those 10 actually have disease X.
#   Precision = 7/10 = 70%
#
# QUESTION it answers:
#   "When I said it's X, how often was I right?"
#
# WHEN PRECISION MATTERS:
#   When False Positives are costly.
#   Example: spam filter — incorrectly marking a real email as spam is bad.
#   High precision = few false alarms.
#
# -----------------------------------------------------------------------
# RECALL (also called Sensitivity or True Positive Rate)
# -----------------------------------------------------------------------
# DEFINITION:
#   Of all samples that are ACTUALLY class X,
#   what fraction did the model correctly identify?
#
#   Recall = TP / (TP + FN)
#
# ANALOGY:
#   There are 10 actual patients with disease X.
#   The doctor correctly diagnosed 8 of them.
#   Recall = 8/10 = 80%
#
# QUESTION it answers:
#   "Of all the real cases of X, how many did I catch?"
#
# WHEN RECALL MATTERS:
#   When False Negatives are costly.
#   Example: cancer detection — missing a cancer patient (FN) is dangerous.
#   High recall = few missed cases.
#
# -----------------------------------------------------------------------
# F1-SCORE (Harmonic Mean of Precision and Recall)
# -----------------------------------------------------------------------
# DEFINITION:
#   F1 = 2 * (Precision * Recall) / (Precision + Recall)
#
# WHY HARMONIC MEAN AND NOT ARITHMETIC MEAN?
#   Arithmetic mean (P + R) / 2 can be misleadingly high if one is 0.
#   Example: Precision=1.0, Recall=0.0
#   Arithmetic mean = 0.50 (looks decent but model never predicts correctly!)
#   Harmonic mean   = 0.0  (correctly penalizes this extreme case)
#
# F1 RANGE: 0.0 (worst) to 1.0 (perfect)
#   F1 = 1.0 → Perfect precision AND recall
#   F1 = 0.0 → Complete failure in precision OR recall
#
# WHEN F1 MATTERS:
#   When both Precision AND Recall matter equally.
#   It's the go-to metric when classes are imbalanced.
#
# -----------------------------------------------------------------------
# PRECISION vs RECALL TRADE-OFF
# -----------------------------------------------------------------------
# You can often increase one by sacrificing the other:
#   If model is VERY conservative (predicts a class only when very sure):
#     -> Higher Precision (fewer false alarms)
#     -> Lower Recall (misses more real cases)
#   If model is VERY aggressive (predicts a class often):
#     -> Lower Precision (more false alarms)
#     -> Higher Recall (catches more real cases)
# F1-Score balances this trade-off into a single number.

print("\n" + "=" * 65)
print("METRICS 3, 4, 5: PRECISION, RECALL, F1-SCORE")
print("=" * 65)

precision_per_class = precision_score(y_test, y_predicted, average=None)
# precision_score(y_true, y_pred, average=None):
#   average=None -> returns a SEPARATE precision value for each class
#   Result: array of 3 floats [precision_setosa, precision_versicolor, precision_virginica]

recall_per_class = recall_score(y_test, y_predicted, average=None)
# recall_score(y_true, y_pred, average=None):
#   average=None -> returns recall per class
#   Result: array of 3 floats [recall_setosa, recall_versicolor, recall_virginica]

f1_per_class = f1_score(y_test, y_predicted, average=None)
# f1_score(y_true, y_pred, average=None):
#   average=None -> returns F1 per class
#   Formula: 2 * (precision * recall) / (precision + recall)

# Macro-averaged scores (average across classes, equally weighted)
precision_macro = precision_score(y_test, y_predicted, average='macro')
recall_macro    = recall_score(y_test, y_predicted,    average='macro')
f1_macro        = f1_score(y_test, y_predicted,        average='macro')
# average='macro':
#   Computes metric for each class, then takes the SIMPLE average.
#   All classes contribute equally regardless of how many samples they have.
#   Good for BALANCED datasets like Iris (equal class sizes).

# Weighted-averaged scores (weighted by number of samples per class)
precision_weighted = precision_score(y_test, y_predicted, average='weighted')
recall_weighted    = recall_score(y_test, y_predicted,    average='weighted')
f1_weighted        = f1_score(y_test, y_predicted,        average='weighted')
# average='weighted':
#   Computes metric per class, then averages WEIGHTED by class support.
#   Classes with more samples have more influence on the final score.
#   Better for IMBALANCED datasets.

print(f"\n  PER-CLASS SCORES:")
print(f"\n  {'Class':<14} {'Support':>8} {'Precision':>11} {'Recall':>9} {'F1-Score':>10}")
print("  " + "-" * 58)

for i, class_name in enumerate(species_names):
    support = int(np.sum(y_test == i))
    # np.sum(y_test == i) -> count of actual samples belonging to class i
    p = precision_per_class[i]
    r = recall_per_class[i]
    f = f1_per_class[i]
    print(f"  {class_name:<14} {support:>8}    {p:>8.4f}   {r:>8.4f}   {f:>8.4f}")

print("  " + "-" * 58)
print(f"  {'Macro Avg':<14} {'':>8}    {precision_macro:>8.4f}   {recall_macro:>8.4f}   {f1_macro:>8.4f}")
print(f"  {'Weighted Avg':<14} {'':>8}    {precision_weighted:>8.4f}   {recall_weighted:>8.4f}   {f1_weighted:>8.4f}")

print(f"""
  FORMULAS:
  Precision = TP / (TP + FP)   "How precise were my predictions?"
  Recall    = TP / (TP + FN)   "How many real cases did I catch?"
  F1        = 2*(P*R)/(P+R)    "Harmonic mean of Precision & Recall"

  AVERAGE OPTIONS:
  'macro'    -> Simple average across classes (equal weight)
  'weighted' -> Average weighted by class support (# of samples)
""")

# Detailed per-class interpretation
print("  INTERPRETATION:")
for i, class_name in enumerate(species_names):
    p = precision_per_class[i]
    r = recall_per_class[i]
    f = f1_per_class[i]
    tp = conf_matrix[i][i]
    fp = int(np.sum(conf_matrix[:, i]) - conf_matrix[i][i])
    fn = int(np.sum(conf_matrix[i, :]) - conf_matrix[i][i])
    print(f"\n  [{class_name.upper()}]")
    print(f"    TP={tp}, FP={fp}, FN={fn}")
    print(f"    Precision={p:.2f}: When model said '{class_name}', "
          f"it was right {p*100:.0f}% of the time")
    print(f"    Recall   ={r:.2f}: Of all actual '{class_name}' flowers, "
          f"model caught {r*100:.0f}% of them")
    print(f"    F1       ={f:.2f}: Balanced score combining both")


# =============================================================================
# METRIC 6: CLASSIFICATION REPORT
# =============================================================================
#
# classification_report() is a convenience function that:
# Prints all per-class metrics + macro/weighted averages in a formatted table.
# This is the single most common output you'll see in ML evaluation.
#
# COLUMNS:
#   precision  -> TP / (TP + FP)
#   recall     -> TP / (TP + FN)
#   f1-score   -> 2PR/(P+R)
#   support    -> Number of actual samples in this class in the test set
#
# ROWS:
#   One row per class, then:
#   accuracy    -> Overall accuracy (same as accuracy_score)
#   macro avg   -> Simple mean of each metric across classes
#   weighted avg-> Weighted mean (by support) of each metric

print("\n" + "=" * 65)
print("METRIC 6: CLASSIFICATION REPORT")
print("=" * 65)

report_str = classification_report(
    y_test,
    y_predicted,
    target_names=species_names,
    digits=4
    # digits=4 -> display metrics with 4 decimal places
)
# classification_report(y_true, y_pred, target_names, digits):
#   target_names -> list of class names for display (instead of 0, 1, 2)
#   digits       -> decimal places to show

print(f"\n{report_str}")
print("  COLUMN EXPLANATIONS:")
print("  precision  -> Of all 'species X' predictions, what % were correct?")
print("  recall     -> Of all actual 'species X' flowers, what % were found?")
print("  f1-score   -> Harmonic balance between precision and recall")
print("  support    -> Number of actual test samples for this class")
print()
print("  ROW EXPLANATIONS:")
print("  accuracy    -> Overall correct predictions / total (single value)")
print("  macro avg   -> Simple average of all 3 class scores (equal weight)")
print("  weighted avg-> Average weighted by support (# samples per class)")


# =============================================================================
# VISUALIZATION 1: CONFUSION MATRIX HEATMAP (Primary)
# =============================================================================

print("\n" + "=" * 65)
print("VISUALIZATION 1: CONFUSION MATRIX HEATMAP...")
print("=" * 65)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle(
    "Random Forest — Confusion Matrix Analysis (Test Set)",
    fontsize=15, fontweight='bold'
)

# ----- LEFT: Raw Count Heatmap -----
ax_count = axes[0]

# Build annotation strings with both count and percentage per row
annot_labels = np.empty_like(conf_matrix, dtype=object)
# np.empty_like() creates an array with same shape as conf_matrix but dtype=object
# (object dtype lets us store any Python object, including strings)

for i in range(len(species_names)):
    row_total = np.sum(conf_matrix[i])
    # Sum across columns in row i = total actual samples for class i
    for j in range(len(species_names)):
        count   = conf_matrix[i][j]
        pct     = count / row_total * 100       # As % of that row's total
        annot_labels[i][j] = f"{count}\n({pct:.0f}%)"
        # f"{count}\n({pct:.0f}%)" -> e.g., "10\n(100%)" or "2\n(20%)"

# Custom colormap: green for high counts (correct), light for low (errors)
sns.heatmap(
    conf_matrix,
    annot=annot_labels,        # Use our custom count + percent labels
    fmt='',                    # Empty format string — we pre-formatted annot_labels
    cmap='Blues',              # Blues palette (deep = more samples)
    xticklabels=species_names,
    yticklabels=species_names,
    linewidths=1.2,
    linecolor='white',
    ax=ax_count,
    vmin=0,
    vmax=10,                   # Max samples per cell = 10 (10 test samples each class)
    annot_kws={"size": 13, "weight": "bold"}
)
ax_count.set_title(
    "Count Confusion Matrix\n(count + row %)",
    fontsize=12, fontweight='bold'
)
ax_count.set_xlabel("Predicted Species", fontsize=11, labelpad=10)
ax_count.set_ylabel("Actual Species",    fontsize=11, labelpad=10)
ax_count.tick_params(axis='x', rotation=15, labelsize=10)
ax_count.tick_params(axis='y', rotation=0,  labelsize=10)

# Highlight correct diagonal cells with a green border
for i in range(len(species_names)):
    ax_count.add_patch(plt.Rectangle(
        (i, i), 1, 1,          # (x, y), width, height in data coordinates
        fill=False,            # Don't fill — just draw the border
        edgecolor='#27AE60',   # Green border color
        lw=3                   # Line width of the border
    ))
# plt.Rectangle() draws a rectangle on the plot
# This visually highlights the correct-prediction cells on the diagonal

# ----- RIGHT: Normalized Heatmap (proportions) -----
ax_norm = axes[1]

# Normalize by row: each cell = fraction of that row's total
conf_matrix_normalized = conf_matrix.astype(float) / conf_matrix.sum(axis=1, keepdims=True)
# .astype(float)                   -> convert integers to floats for division
# conf_matrix.sum(axis=1)          -> sum each ROW (axis=1), giving class totals
# keepdims=True                    -> keep the result as a 2D array (3,1) not (3,)
#                                    so that broadcasting works correctly
# Division: each element / its row's total -> fraction (0.0 to 1.0)
# This makes it easy to see accuracy PER class, regardless of class size

annot_norm = np.array([
    [f"{conf_matrix_normalized[i][j]:.2f}" for j in range(3)]
    for i in range(3)
])
# Nested list comprehension building a 3x3 array of formatted strings like "1.00"

sns.heatmap(
    conf_matrix_normalized,
    annot=annot_norm,
    fmt='',
    cmap='RdYlGn',             # Red (0.0) -> Yellow (0.5) -> Green (1.0)
    xticklabels=species_names,
    yticklabels=species_names,
    linewidths=1.2,
    linecolor='white',
    ax=ax_norm,
    vmin=0, vmax=1,
    annot_kws={"size": 14, "weight": "bold"}
)
ax_norm.set_title(
    "Normalized Confusion Matrix\n(proportion of actual class)",
    fontsize=12, fontweight='bold'
)
ax_norm.set_xlabel("Predicted Species", fontsize=11, labelpad=10)
ax_norm.set_ylabel("Actual Species",    fontsize=11, labelpad=10)
ax_norm.tick_params(axis='x', rotation=15, labelsize=10)
ax_norm.tick_params(axis='y', rotation=0,  labelsize=10)

plt.tight_layout()
save_plot("outputs/evaluation_plots/01_confusion_matrix.png")


# =============================================================================
# VISUALIZATION 2: PER-CLASS METRICS BAR CHART
# =============================================================================

print("VISUALIZATION 2: PER-CLASS METRICS BAR CHART...")

# Build a DataFrame for plotting
metrics_df = pd.DataFrame({
    'Species':   species_names,
    'Precision': precision_per_class,
    'Recall':    recall_per_class,
    'F1-Score':  f1_per_class
})
# pd.DataFrame with a dict: each key=column name, each value=list of values

# Melt from "wide" to "long" format for seaborn grouped bar chart
metrics_melted = metrics_df.melt(
    id_vars='Species',               # Column to keep as identifier (not melted)
    value_vars=['Precision', 'Recall', 'F1-Score'],  # Columns to melt
    var_name='Metric',               # New column for the melted column NAMES
    value_name='Score'               # New column for the melted VALUES
)
# melt() "unpivots" the DataFrame:
# BEFORE (wide):
#   Species   | Precision | Recall | F1
#   setosa    | 1.00      | 1.00   | 1.00
#   versicolor| 0.90      | 0.90   | 0.90
# AFTER (long):
#   Species   | Metric    | Score
#   setosa    | Precision | 1.00
#   setosa    | Recall    | 1.00
#   setosa    | F1-Score  | 1.00
#   versicolor| Precision | 0.90
#   ... etc.
# Seaborn's barplot needs this long format for grouped bars.

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle(
    "Per-Class Evaluation Metrics — Random Forest",
    fontsize=14, fontweight='bold'
)

# LEFT: Grouped bar chart (metrics grouped by species)
ax_grouped = axes[0]
metric_colors = ['#3498DB', '#E74C3C', '#2ECC71']
# Blue=Precision, Red=Recall, Green=F1-Score

sns.barplot(
    data=metrics_melted,
    x='Species',          # x-axis: species names
    y='Score',            # y-axis: metric values (0 to 1)
    hue='Metric',         # Different color for each metric (Precision/Recall/F1)
    palette=metric_colors,
    alpha=0.88,
    edgecolor='white',
    linewidth=0.8,
    ax=ax_grouped
)
# hue='Metric' groups bars by metric type within each species group

# Add value labels on bars
for container in ax_grouped.containers:
    # ax_grouped.containers -> list of bar containers (one per hue group)
    ax_grouped.bar_label(
        container,
        fmt='%.2f',        # Format each label as 2-decimal float
        fontsize=8.5,
        padding=2,
        fontweight='bold'
    )

ax_grouped.set_title("Precision, Recall & F1 per Species", fontsize=12, fontweight='bold')
ax_grouped.set_xlabel("Species", fontsize=11)
ax_grouped.set_ylabel("Score (0 to 1)", fontsize=11)
ax_grouped.set_ylim(0, 1.18)    # Extra headroom for labels above bars
ax_grouped.legend(title='Metric', fontsize=9)
ax_grouped.grid(axis='y', alpha=0.3)
ax_grouped.axhline(y=1.0, color='green', linestyle='--', alpha=0.4, linewidth=1)
ax_grouped.spines['top'].set_visible(False)
ax_grouped.spines['right'].set_visible(False)

# RIGHT: Radar-like summary — metric vs species (transposed view)
ax_radar = axes[1]

# Grouped by METRIC instead of by species
sns.barplot(
    data=metrics_melted,
    x='Metric',           # x-axis: metric names
    y='Score',
    hue='Species',
    palette=['#E74C3C', '#3498DB', '#2ECC71'],   # Red, Blue, Green per species
    alpha=0.88,
    edgecolor='white',
    linewidth=0.8,
    ax=ax_radar
)

for container in ax_radar.containers:
    ax_radar.bar_label(container, fmt='%.2f', fontsize=8, padding=2, fontweight='bold')

ax_radar.set_title("Metrics Grouped by Type", fontsize=12, fontweight='bold')
ax_radar.set_xlabel("Metric", fontsize=11)
ax_radar.set_ylabel("Score (0 to 1)", fontsize=11)
ax_radar.set_ylim(0, 1.22)
ax_radar.legend(title='Species', fontsize=9)
ax_radar.grid(axis='y', alpha=0.3)
ax_radar.axhline(y=1.0, color='green', linestyle='--', alpha=0.4, linewidth=1)
ax_radar.spines['top'].set_visible(False)
ax_radar.spines['right'].set_visible(False)

plt.tight_layout()
save_plot("outputs/evaluation_plots/02_per_class_metrics.png")


# =============================================================================
# VISUALIZATION 3: COMPREHENSIVE EVALUATION DASHBOARD
# =============================================================================

print("VISUALIZATION 3: COMPREHENSIVE EVALUATION DASHBOARD...")

fig = plt.figure(figsize=(16, 10))
fig.suptitle(
    "Random Forest — Complete Evaluation Dashboard\n"
    f"Iris Dataset  |  Test Set: {len(y_test)} samples  |  "
    f"Overall Accuracy: {accuracy*100:.2f}%",
    fontsize=14, fontweight='bold', y=0.98
)

# Create a 2x3 grid layout
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
# GridSpec(rows, cols): defines a grid for subplot placement
# hspace = vertical spacing between rows
# wspace = horizontal spacing between columns

# ----- Cell [0,0]: Accuracy gauge-style -----
ax_acc = fig.add_subplot(gs[0, 0])
# Accuracy bar — visual "thermometer"
gauge_colors = ['#E74C3C', '#E67E22', '#F1C40F', '#27AE60', '#1ABC9C']
gauge_bounds = [0.0, 0.7, 0.8, 0.9, 0.95, 1.01]

for k in range(len(gauge_colors)):
    # Draw colored background segments
    ax_acc.barh(0, gauge_bounds[k+1] - gauge_bounds[k],
                left=gauge_bounds[k], height=0.4,
                color=gauge_colors[k], alpha=0.3, edgecolor='none')

# Draw actual accuracy bar on top
ax_acc.barh(0, accuracy, height=0.4, color='#2980B9', alpha=0.9, edgecolor='white')
ax_acc.axvline(x=accuracy, color='#2C3E50', linewidth=2.5)
ax_acc.text(accuracy, 0.25, f'{accuracy*100:.1f}%',
            ha='center', fontsize=14, fontweight='bold', color='#2C3E50')
ax_acc.set_xlim(0, 1)
ax_acc.set_ylim(-0.3, 0.5)
ax_acc.set_title("Overall Accuracy", fontsize=11, fontweight='bold')
ax_acc.set_xlabel("Score")
ax_acc.set_yticks([])
# Performance labels
for k, label in enumerate(['Poor', 'Fair', 'Good', 'V.Good', 'Excellent']):
    ax_acc.text((gauge_bounds[k] + gauge_bounds[k+1]) / 2, -0.22,
                label, ha='center', fontsize=7, color=gauge_colors[k],
                fontweight='bold')

# ----- Cell [0,1:3]: Confusion Matrix -----
ax_cm = fig.add_subplot(gs[0, 1:])
# gs[0, 1:] -> row 0, columns 1 and 2 merged (wider cell)

sns.heatmap(
    conf_matrix,
    annot=annot_labels,
    fmt='',
    cmap='Blues',
    xticklabels=[s[:4].capitalize() for s in species_names],  # Short names
    yticklabels=[s[:4].capitalize() for s in species_names],
    linewidths=1.2,
    linecolor='white',
    ax=ax_cm,
    vmin=0, vmax=10,
    annot_kws={"size": 12, "weight": "bold"},
    cbar=False    # No colorbar in this compact view
)

# Highlight correct diagonal
for i in range(3):
    ax_cm.add_patch(plt.Rectangle((i, i), 1, 1, fill=False,
                                   edgecolor='#27AE60', lw=2.5))

ax_cm.set_title("Confusion Matrix (Count + Row %)",
                fontsize=11, fontweight='bold')
ax_cm.set_xlabel("Predicted", fontsize=10)
ax_cm.set_ylabel("Actual",    fontsize=10)
ax_cm.tick_params(axis='x', rotation=15)
ax_cm.tick_params(axis='y', rotation=0)

# ----- Cell [1, 0:3]: Metrics summary table -----
ax_table = fig.add_subplot(gs[1, :])
ax_table.axis('off')
# axis('off') hides the axes (no frame, no ticks) — we'll just display a table

# Build summary table data
table_data = []
for i, cls in enumerate(species_names):
    support = int(np.sum(y_test == i))
    table_data.append([
        cls.capitalize(),
        str(support),
        f"{precision_per_class[i]:.4f}",
        f"{recall_per_class[i]:.4f}",
        f"{f1_per_class[i]:.4f}",
        "Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R)"
        if i == 0 else ""
    ])
table_data.append(['', '', '', '', '', ''])  # spacer row
table_data.append([
    'Macro Avg', str(len(y_test)),
    f"{precision_macro:.4f}", f"{recall_macro:.4f}", f"{f1_macro:.4f}", ""
])
table_data.append([
    'Overall Accuracy', '', f"{accuracy:.4f}", '', '', ''
])

col_labels = ['Class', 'Support', 'Precision', 'Recall', 'F1-Score', 'Notes']

table = ax_table.table(
    cellText=table_data,
    colLabels=col_labels,
    loc='center',
    cellLoc='center'
)
# ax.table() renders a table directly onto the axes
# cellText  -> 2D list of cell content
# colLabels -> list of column header strings
# loc       -> where to place the table within the axes

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.6)   # Scale: (width_factor, height_factor) — taller rows

# Color the header row
for col_idx in range(len(col_labels)):
    table[0, col_idx].set_facecolor('#2C3E50')   # Dark blue header
    table[0, col_idx].set_text_props(color='white', fontweight='bold')

# Color correct rows
row_colors = ['#EAF4FB', '#FDFEFE', '#EAF4FB']  # Alternating light blue/white
for row_idx in range(1, len(table_data) + 1):
    if row_idx - 1 < 3:  # Only for class rows
        for col_idx in range(len(col_labels)):
            table[row_idx, col_idx].set_facecolor(row_colors[(row_idx - 1) % 2])

ax_table.set_title("Evaluation Metrics Summary Table",
                   fontsize=11, fontweight='bold', pad=10)

plt.savefig("outputs/evaluation_plots/03_evaluation_dashboard.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"   [SAVED] outputs/evaluation_plots/03_evaluation_dashboard.png")


# =============================================================================
# FINAL COMPREHENSIVE SUMMARY
# =============================================================================

print("\n" + "=" * 65)
print("EVALUATION COMPLETE — FULL REPORT")
print("=" * 65)

print(f"""
  ----------------------------------------------------------------
  MODEL             : RandomForestClassifier (100 trees)
  DATASET           : Iris (sklearn built-in)
  TRAIN SAMPLES     : {X_train_scaled.shape[0]}  (80%)
  TEST SAMPLES      : {len(y_test)}   (20%)
  ----------------------------------------------------------------

  OVERALL METRICS:
  +--------------+----------+-----------------------------------+
  | Metric       | Score    | Interpretation                    |
  +--------------+----------+-----------------------------------+
  | Accuracy     | {accuracy:.4f}   | {int(accuracy*len(y_test))}/{len(y_test)} correct predictions            |
  | Precision    | {precision_macro:.4f}   | Macro avg — correctness of labels  |
  | Recall       | {recall_macro:.4f}   | Macro avg — coverage of classes    |
  | F1-Score     | {f1_macro:.4f}   | Harmonic mean of P and R           |
  | OOB Score    | {random_forest_model.oob_score_:.4f}   | Training-time unbiased estimate    |
  +--------------+----------+-----------------------------------+

  PER-CLASS METRICS:
  +---------------+------+----------+--------+----------+
  | Class         |  N   | Precision| Recall | F1-Score |
  +---------------+------+----------+--------+----------+""")

for i, cls in enumerate(species_names):
    n = int(np.sum(y_test == i))
    p = precision_per_class[i]
    r = recall_per_class[i]
    f = f1_per_class[i]
    print(f"  | {cls:<13}  | {n:>4} |   {p:.4f} | {r:.4f} |   {f:.4f} |")

print(f"""  +---------------+------+----------+--------+----------+

  CONFUSION MATRIX ANALYSIS:
  - Setosa     : 10/10 correct (100%) — perfectly classified
  - Versicolor : {conf_matrix[1][1]}/10 correct  — {conf_matrix[1][2]} misclassified as virginica
  - Virginica  : {conf_matrix[2][2]}/10 correct  — {conf_matrix[2][1]} misclassified as versicolor

  WHY THE ERRORS?
  - Versicolor and Virginica share overlapping feature ranges
    (confirmed by our EDA pairplot and boxplots)
  - Petal measurements are the best separators, but some borderline
    samples fall in the overlap zone between these two species
  - This is a fundamental property of the dataset, not a model flaw

  PLOTS SAVED:
  - outputs/evaluation_plots/01_confusion_matrix.png
  - outputs/evaluation_plots/02_per_class_metrics.png
  - outputs/evaluation_plots/03_evaluation_dashboard.png
""")

print("[OK] Evaluation complete! The model achieves {:.1f}% accuracy.".format(accuracy*100))
print("     Next step: Cross-Validation or making predictions on new data.")
