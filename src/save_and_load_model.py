# =============================================================================
# FILE: save_and_load_model.py
# PURPOSE: 1) Show Feature Importance for the Random Forest model
#          2) Save the trained model and scaler to disk using joblib
#          3) Load them back and make a new prediction
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib # Library used to save and load Python objects (like ML models)

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Create directories for outputs if they don't exist
os.makedirs("outputs/feature_importance", exist_ok=True)
os.makedirs("models", exist_ok=True)

def separator(char="=", width=80):
    print(char * width)

# =============================================================================
# STEP 1: TRAIN THE MODEL (To have something to evaluate and save)
# =============================================================================
separator()
print("STEP 1: PREPARING AND TRAINING THE RANDOM FOREST MODEL")
separator()

# Load Data
iris = datasets.load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale Data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Convert back to dataframe to keep feature names for the model
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=iris.feature_names)

# Train Model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled_df, y_train)

print("Model trained successfully.")
print()

# =============================================================================
# STEP 2: FEATURE IMPORTANCE
# =============================================================================
separator()
print("STEP 2: FEATURE IMPORTANCE")
separator()

# Random Forest calculates feature importance internally during training.
# It measures how much each feature contributes to reducing impurity (Gini importance)
# across all the decision trees in the forest.
importances = rf_model.feature_importances_
feature_names = iris.feature_names

# Create a DataFrame to view the importances easily
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("Feature Importance Scores:")
for index, row in importance_df.iterrows():
    print(f"  - {row['Feature']:<20}: {row['Importance']*100:.2f}%")
print()

# Plotting the Feature Importances
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df, palette='viridis')
plt.title('Random Forest Feature Importance - Iris Dataset', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score (0 to 1)')
plt.ylabel('Flower Measurements')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()

plot_path = "outputs/feature_importance/rf_feature_importance.png"
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"[SAVED] Feature Importance Chart to: {plot_path}")
print()


# =============================================================================
# STEP 3: SAVING THE MODEL AND SCALER
# =============================================================================
separator()
print("STEP 3: SAVING THE MODEL USING JOBLIB")
separator()

# WHY SAVE THE SCALER TOO?
# Any new data we want to predict MUST be scaled in the exact same way as the
# training data. Therefore, we must save the fitted scaler alongside the model.

model_path = "models/iris_model.pkl"
scaler_path = "models/iris_scaler.pkl"

# joblib.dump() serializes the Python objects and writes them to a file.
joblib.dump(rf_model, model_path)
joblib.dump(scaler, scaler_path)

print(f"Model successfully saved to  : {model_path}")
print(f"Scaler successfully saved to : {scaler_path}")
print()


# =============================================================================
# STEP 4: LOADING THE MODEL AND MAKING A PREDICTION
# =============================================================================
separator()
print("STEP 4: LOADING THE MODEL AND MAKING A PREDICTION")
separator()

# Imagine this is a completely new Python script running on a different day...

# 1. Load the model and scaler back into memory using joblib.load()
loaded_model = joblib.load(model_path)
loaded_scaler = joblib.load(scaler_path)

print("Model and Scaler loaded successfully from disk.")

# 2. Define a new, unseen flower's measurements
# Measurements: Sepal Length, Sepal Width, Petal Length, Petal Width
new_flower_measurements = [[5.1, 3.5, 1.4, 0.2]]
print(f"\nNew Flower Measurements (raw): {new_flower_measurements[0]}")

# 3. Create a DataFrame for the new measurements with proper feature names
new_flower_df = pd.DataFrame(new_flower_measurements, columns=feature_names)

# 4. Scale the new measurements using the LOADED scaler
scaled_new_flower = loaded_scaler.transform(new_flower_df)

# We must convert it back to a dataframe with column names to prevent sklearn warnings
scaled_new_flower_df = pd.DataFrame(scaled_new_flower, columns=feature_names)

# 5. Make the prediction using the LOADED model
prediction_code = loaded_model.predict(scaled_new_flower_df)[0]
prediction_probabilities = loaded_model.predict_proba(scaled_new_flower_df)[0]

# 6. Convert numeric label back to species name
species_map = {0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'}
predicted_species = species_map[prediction_code]
confidence = prediction_probabilities[prediction_code] * 100

print(f"\n--- PREDICTION RESULTS ---")
print(f"Predicted Species : {predicted_species.upper()}")
print(f"Confidence Level  : {confidence:.2f}%")
print("--------------------------")
print("\nProcess Complete!")
