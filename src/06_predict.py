# =============================================================================
# FILE: 06_predict.py
# STEP 6: Make Predictions on Brand New / Custom Flower Measurements
# =============================================================================
# PURPOSE:
#   - Load the saved trained model and scaler parameters
#   - Accept new flower measurements as input
#   - Scale the input using the same scaler used during training
#   - Predict the species and show the confidence of each class
#   - Visualize the prediction results
# =============================================================================

import numpy as np          # For array operations
import pickle               # For loading the saved model
import pandas as pd         # For displaying results in table format
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving files
import matplotlib.pyplot as plt  # For visualization
import matplotlib.patches as mpatches  # For creating custom legend items
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

os.makedirs("outputs/plots", exist_ok=True)

# =============================================================================
# STEP 6.1: Load the Trained Model and Class Names
# =============================================================================

# Load the best model (trained in Step 4)
with open("outputs/best_model.pkl", 'rb') as model_file:
    model = pickle.load(model_file)

# Load the saved model name
with open("outputs/best_model_name.txt", 'r') as f:
    model_name = f.read()

# Load class names (e.g., ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica'])
class_names = np.load("outputs/class_names.npy", allow_pickle=True)

print("=" * 60)
print(f"LOADED MODEL: {model_name}")
print(f"CLASSES: {list(class_names)}")
print("=" * 60)

# =============================================================================
# STEP 6.2: Rebuild the Scaler from Training Data
# =============================================================================
# We cannot save a fitted StandardScaler directly with np.save (it's an object).
# Instead, we reload the original training data and refit the scaler.
# This is the same procedure done in 03_preprocess.py ? so results are identical.

original_df = pd.read_csv("data/iris.csv")
original_df.columns = [col.strip().lower().replace(" ", "_") for col in original_df.columns]

feature_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
target_column   = 'species'

from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
X_all = original_df[feature_columns]
y_all = label_encoder.fit_transform(original_df[target_column])

# Recreate the same train/test split to get X_train
X_train, _, _, _ = train_test_split(
    X_all, y_all,
    test_size=0.2, random_state=42, stratify=y_all
)

# Refit the scaler on training data (same as done in preprocessing)
scaler = StandardScaler()
scaler.fit(X_train)  # Learns mean and std from training data only

print("[OK] Scaler re-fitted on training data")
print(f"   Feature means: {scaler.mean_.round(3)}")

# =============================================================================
# STEP 6.3: Define New Flower Samples to Predict
# =============================================================================
# These are hypothetical new flower measurements (not from the original dataset).
# Each row = [sepal_length, sepal_width, petal_length, petal_width] in cm.
#
# You can change these values to predict any flower!

new_flower_samples = [
    # [sepal_length, sepal_width, petal_length, petal_width]
    [5.1, 3.5, 1.4, 0.2],   # Should be Setosa     (small petal)
    [6.2, 2.9, 4.3, 1.3],   # Should be Versicolor (medium measurements)
    [7.7, 3.0, 6.1, 2.3],   # Should be Virginica  (large petal)
    [5.5, 2.6, 4.4, 1.2],   # Ambiguous case
    [6.0, 3.0, 5.0, 1.8],   # Another borderline case
]

# Column names for display
sample_column_names = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']

# Convert to DataFrame for nice display
new_samples_df = pd.DataFrame(new_flower_samples, columns=sample_column_names)

print("\n" + "=" * 60)
print("NEW FLOWER SAMPLES TO PREDICT")
print("=" * 60)
print(new_samples_df.to_string(index=True))
print("\n(All measurements are in centimeters)")

# =============================================================================
# STEP 6.4: Scale the New Samples
# =============================================================================
# We MUST apply the same scaling as we did during training.
# If we skip scaling, the model will produce wrong predictions because
# it was trained on scaled data but receiving raw data.
#
# We use .transform() (not fit_transform!) because:
#   - fit_transform() would recalculate mean & std from new data -> wrong
#   - transform() applies the SAME mean & std from the training data -> correct

new_samples_array  = np.array(new_flower_samples)    # Convert list to numpy array
new_samples_scaled = scaler.transform(new_samples_array)  # Scale using training stats

print("\n" + "=" * 60)
print("SCALED INPUT (what the model sees)")
print("=" * 60)
print(new_samples_scaled.round(3))

# =============================================================================
# STEP 6.5: Make Predictions
# =============================================================================
# model.predict() -> returns the predicted class index (0, 1, or 2)
# model.predict_proba() -> returns the probability for EACH class
# (Only available for models that support probability estimation)

predicted_indices = model.predict(new_samples_scaled)
# predicted_indices is an array like [0, 1, 2, 1, 2]
# Each number = the class index -> we map it to the class name using class_names

predicted_species = [class_names[idx] for idx in predicted_indices]
# List comprehension: go through each predicted index and look up the species name

# Try to get probability scores (not all models support this)
has_probabilities = hasattr(model, "predict_proba")
# hasattr() checks if the model has a 'predict_proba' method

if has_probabilities:
    probability_scores = model.predict_proba(new_samples_scaled)
    # Returns a 2D array of shape (n_samples, n_classes)
    # Each row sums to 1.0 (100% probability distributed across 3 classes)
else:
    probability_scores = None
    print("\n[WARN]  This model does not support probability scores.")

# =============================================================================
# STEP 6.6: Display Results
# =============================================================================
print("\n" + "=" * 60)
print("PREDICTION RESULTS")
print("=" * 60)

species_emoji = {
    "Iris-setosa":     "[Setosa]",
    "Iris-versicolor": "[Versicolor]",
    "Iris-virginica":  "[Virginica]"
}

for sample_index in range(len(new_flower_samples)):
    measurements  = new_flower_samples[sample_index]
    predicted     = predicted_species[sample_index]
    emoji         = species_emoji.get(predicted, "[Iris]")

    print(f"\n  Sample #{sample_index + 1}")
    print(f"    Input       : SL={measurements[0]}, SW={measurements[1]}, "
          f"PL={measurements[2]}, PW={measurements[3]}")
    print(f"    Prediction  : {emoji} {predicted}")

    if probability_scores is not None:
        print(f"    Confidence  :")
        for class_idx, class_name in enumerate(class_names):
            probability = probability_scores[sample_index][class_idx]
            bar_length  = int(probability * 30)           # Scale to 30 chars
            bar_filled  = "?" * bar_length                # Filled portion
            bar_empty   = "?" * (30 - bar_length)         # Empty portion
            marker      = " <- Predicted!" if class_name == predicted else ""
            print(f"      {class_name:<18}: {bar_filled}{bar_empty} {probability*100:5.1f}%{marker}")

# =============================================================================
# STEP 6.7: Visualize Prediction Probabilities
# =============================================================================
if probability_scores is not None:
    print("\n[PLOT] Generating Prediction Probability Plot...")

    n_samples      = len(new_flower_samples)
    bar_width      = 0.25
    x_positions    = np.arange(n_samples)
    sample_labels  = [f"Sample #{i+1}" for i in range(n_samples)]
    colors         = ["#E74C3C", "#3498DB", "#2ECC71"]  # Red, Blue, Green

    fig, ax = plt.subplots(figsize=(12, 6))

    for class_idx, (class_name, color) in enumerate(zip(class_names, colors)):
        # Extract probability for this class across all samples
        class_probabilities = probability_scores[:, class_idx]
        # [:, class_idx] -> all rows, column = class_idx

        short_name = class_name.replace("Iris-", "")
        offset     = (class_idx - 1) * (bar_width + 0.02)
        # Offset bars: -1 -> left, 0 -> center, +1 -> right

        ax.bar(
            x_positions + offset,
            class_probabilities,
            width=bar_width,
            label=short_name,
            color=color,
            alpha=0.85,
            edgecolor='white',
            linewidth=0.8
        )

    # Mark the predicted species with a star annotation
    for sample_idx, pred_species in enumerate(predicted_species):
        pred_class_idx = list(class_names).index(pred_species)
        prob_height    = probability_scores[sample_idx][pred_class_idx]
        x_star         = sample_idx + (pred_class_idx - 1) * (bar_width + 0.02)
        ax.annotate("*", xy=(x_star, prob_height + 0.02),
                    ha='center', fontsize=12)

    ax.set_title(f"Prediction Probabilities per Sample\n{model_name}",
                 fontsize=14, fontweight='bold')
    ax.set_xlabel("Sample", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(sample_labels, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.legend(title="Species", fontsize=10)
    ax.yaxis.grid(True, alpha=0.3)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.4, linewidth=1)
    # Horizontal dashed line at 0.5 = 50% confidence threshold

    plt.tight_layout()
    prediction_plot_path = "outputs/plots/08_prediction_probabilities.png"
    plt.savefig(prediction_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [OK] Saved: {prediction_plot_path}")

print("\n" + "=" * 60)
print("[OK] Step 6 Complete: Predictions made successfully!")
print("=" * 60)
print("\n[DONE] PROJECT COMPLETE!")
print("   All 6 steps finished:")
print("   1. [OK] Data Loaded & Inspected")
print("   2. [OK] Exploratory Data Analysis")
print("   3. [OK] Data Preprocessed & Split")
print("   4. [OK] Model Trained & Saved")
print("   5. [OK] Model Evaluated on Test Set")
print("   6. [OK] Predictions on New Data")
print("\n   ? Check outputs/plots/ for all generated visualizations!")
