# =============================================================================
# FILE: 05_evaluate.py
# STEP 5: Evaluate the Best Model on the Test Set
# =============================================================================
# PURPOSE:
#   - Load the trained model and test data
#   - Make predictions on the unseen test set
#   - Calculate accuracy, precision, recall, F1-score
#   - Generate a Confusion Matrix and Classification Report
#   - Visualize evaluation results and save plots
# =============================================================================
#
# EVALUATION METRICS EXPLAINED:
#
#   Accuracy   -> What % of all predictions were correct?
#                = (Correct Predictions) / (Total Predictions)
#
#   Precision  -> Of all flowers predicted as species X, how many actually were X?
#                = True Positives / (True Positives + False Positives)
#
#   Recall     -> Of all flowers that ARE species X, how many did we correctly find?
#                = True Positives / (True Positives + False Negatives)
#
#   F1-Score   -> Harmonic mean of Precision and Recall (balances both metrics)
#                = 2 ? (Precision ? Recall) / (Precision + Recall)
#
#   Confusion Matrix -> Table showing counts of correct and incorrect predictions
#                      per class
# =============================================================================

import numpy as np            # For loading saved arrays
import pickle                 # For loading the saved model
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving files
import matplotlib.pyplot as plt   # For plotting
import seaborn as sns             # For heatmap visualization

# scikit-learn evaluation utilities
from sklearn.metrics import (
    accuracy_score,           # Computes overall accuracy
    classification_report,    # Full report with precision, recall, F1 per class
    confusion_matrix,         # Matrix of correct/incorrect predictions per class
    ConfusionMatrixDisplay     # Helper to display confusion matrix as a plot
)

import os
os.makedirs("outputs/plots", exist_ok=True)

# =============================================================================
# STEP 5.1: Load Saved Model and Test Data
# =============================================================================

# Load the trained model from the pickle file
with open("outputs/best_model.pkl", 'rb') as model_file:
    # 'rb' = read in binary mode
    best_model = pickle.load(model_file)
    # pickle.load() -> deserializes the model back into a Python object

# Load the model name (saved as a text file in training step)
with open("outputs/best_model_name.txt", 'r') as f:
    best_model_name = f.read()

# Load preprocessed test data and class labels
X_test      = np.load("outputs/X_test_scaled.npy")
y_test      = np.load("outputs/y_test.npy")
class_names = np.load("outputs/class_names.npy", allow_pickle=True)

print("=" * 60)
print("DATA LOADED")
print("=" * 60)
print(f"  Model          : {best_model_name}")
print(f"  Test samples   : {X_test.shape[0]}")
print(f"  Test features  : {X_test.shape[1]}")
print(f"  Classes        : {list(class_names)}")

# =============================================================================
# STEP 5.2: Make Predictions on Test Set
# =============================================================================
# model.predict() runs the trained model on new/unseen data
# X_test -> the 30 test samples (20% of 150)
# y_predicted -> the model's predicted class for each sample

y_predicted = best_model.predict(X_test)

print("\n" + "=" * 60)
print("PREDICTIONS vs ACTUAL LABELS")
print("=" * 60)
print(f"{'Sample':>7}  {'Actual':>20}  {'Predicted':>20}  {'Correct?':>9}")
print("-" * 65)

correct_count = 0
for sample_index in range(len(y_test)):
    actual_class    = class_names[y_test[sample_index]]
    predicted_class = class_names[y_predicted[sample_index]]
    is_correct      = "[OK]" if actual_class == predicted_class else "[X]"
    if actual_class == predicted_class:
        correct_count += 1
    print(f"{sample_index+1:>7}  {actual_class:>20}  {predicted_class:>20}  {is_correct:>9}")

print(f"\nCorrect: {correct_count}/{len(y_test)}")

# =============================================================================
# STEP 5.3: Calculate Overall Accuracy
# =============================================================================
# accuracy_score() compares y_test (true labels) with y_predicted
# and returns the fraction of correct predictions

test_accuracy = accuracy_score(y_test, y_predicted)
# Example: if 28 out of 30 are correct -> accuracy = 28/30 = 0.9333 = 93.33%

print("\n" + "=" * 60)
print(f"TEST ACCURACY: {test_accuracy * 100:.2f}%")
print("=" * 60)

# =============================================================================
# STEP 5.4: Classification Report
# =============================================================================
# classification_report() gives per-class precision, recall, and F1-score.
# It also gives macro/weighted averages across all classes.

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT (Per-Class Metrics)")
print("=" * 60)

report = classification_report(
    y_test,           # True labels
    y_predicted,      # Predicted labels
    target_names=class_names   # Use species names instead of numbers
)
print(report)

# =============================================================================
# STEP 5.5: Confusion Matrix
# =============================================================================
# A Confusion Matrix is a square table (3?3 for 3 classes) where:
#   - Rows = True (Actual) Classes
#   - Columns = Predicted Classes
#   - Diagonal cells = Correct predictions
#   - Off-diagonal cells = Mistakes (false positives or false negatives)

conf_matrix = confusion_matrix(y_test, y_predicted)

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)
print(conf_matrix)
print(f"\nRows    = Actual Species (True Label)")
print(f"Columns = Predicted Species (Model Output)")
print(f"Diagonal entries = Correct predictions [OK]")

# =============================================================================
# STEP 5.6: Plot Confusion Matrix as Heatmap
# =============================================================================
print("\n[PLOT] Generating Confusion Matrix Plot...")

fig, ax = plt.subplots(figsize=(8, 6))

# Short class names for display (remove "Iris-" prefix)
short_class_names = [name.replace("Iris-", "") for name in class_names]

# Draw heatmap using seaborn
heatmap = sns.heatmap(
    conf_matrix,
    annot=True,               # Show numbers inside each cell
    fmt="d",                  # Format numbers as integers (no decimals)
    cmap="Blues",             # Blue color scale
    xticklabels=short_class_names,   # Column labels (predicted)
    yticklabels=short_class_names,   # Row labels (actual)
    linewidths=0.5,
    ax=ax
)

ax.set_title(f"Confusion Matrix ? {best_model_name}\n(Test Accuracy: {test_accuracy*100:.2f}%)",
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Predicted Species", fontsize=12, labelpad=10)
ax.set_ylabel("Actual Species",    fontsize=12, labelpad=10)

plt.tight_layout()
conf_matrix_path = "outputs/plots/06_confusion_matrix.png"
plt.savefig(conf_matrix_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {conf_matrix_path}")

# =============================================================================
# STEP 5.7: Bar Chart ? Per-Class Precision, Recall, F1-Score
# =============================================================================
print("[PLOT] Generating Per-Class Metrics Bar Chart...")

from sklearn.metrics import precision_score, recall_score, f1_score

# Calculate per-class metrics
# average=None -> compute metric for EACH class individually (returns array)
precision_per_class = precision_score(y_test, y_predicted, average=None)
recall_per_class    = recall_score(y_test,    y_predicted, average=None)
f1_per_class        = f1_score(y_test,        y_predicted, average=None)

# Set up the bar chart
x = np.arange(len(class_names))  # [0, 1, 2] -> positions for groups of bars
bar_width = 0.25                  # Width of each individual bar
bar_gap   = 0.03                  # Small gap between bar groups

fig, ax = plt.subplots(figsize=(10, 6))

# Draw 3 groups of bars side by side
bars_precision = ax.bar(x - bar_width - bar_gap, precision_per_class,
                        width=bar_width, label='Precision', color='#3498DB', alpha=0.85)
bars_recall    = ax.bar(x,                        recall_per_class,
                        width=bar_width, label='Recall',    color='#2ECC71', alpha=0.85)
bars_f1        = ax.bar(x + bar_width + bar_gap,  f1_per_class,
                        width=bar_width, label='F1-Score',  color='#E74C3C', alpha=0.85)

# Add value labels on top of each bar
def add_bar_labels(bars):
    """Add the numeric value above each bar."""
    for bar in bars:
        height = bar.get_height()  # Height of the bar = metric value
        ax.annotate(
            f'{height:.2f}',       # Format to 2 decimal places
            xy=(bar.get_x() + bar.get_width() / 2, height),  # Position above bar
            xytext=(0, 4),         # Offset: 4 points above the bar top
            textcoords="offset points",
            ha='center', va='bottom', fontsize=9
        )

add_bar_labels(bars_precision)
add_bar_labels(bars_recall)
add_bar_labels(bars_f1)

# Configure axes
ax.set_title(f"Precision, Recall & F1-Score per Species\n{best_model_name}",
             fontsize=14, fontweight='bold')
ax.set_xlabel("Species", fontsize=12)
ax.set_ylabel("Score (0 to 1)", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(short_class_names, fontsize=11)
ax.set_ylim(0, 1.15)  # Leave room for labels above bars
ax.legend(fontsize=11)
ax.yaxis.grid(True, alpha=0.4)  # Subtle horizontal grid lines

plt.tight_layout()
metrics_plot_path = "outputs/plots/07_per_class_metrics.png"
plt.savefig(metrics_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   [OK] Saved: {metrics_plot_path}")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("EVALUATION SUMMARY")
print("=" * 60)
print(f"  Model           : {best_model_name}")
print(f"  Test Accuracy   : {test_accuracy * 100:.2f}%")
print(f"  Total Samples   : {len(y_test)}")
print(f"  Correct         : {correct_count}")
print(f"  Incorrect       : {len(y_test) - correct_count}")

print("\n[OK] Step 5 Complete: Evaluation finished!")
print("   -> Next: Run 06_predict.py to make predictions on new data")
