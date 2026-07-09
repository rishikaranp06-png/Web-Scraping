# =============================================================================
# FILE: compare_models.py
# PURPOSE: Train, evaluate, and compare multiple machine learning algorithms
#          on the Iris dataset to find the best performing model.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Import all the models we want to compare
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# Import evaluation metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

os.makedirs("outputs/model_comparison", exist_ok=True)

def separator(char="=", width=80):
    print(char * width)

separator()
print("MODEL COMPARISON ON IRIS DATASET")
separator()

# =============================================================================
# STEP 1: DATA PREPARATION
# =============================================================================

# Load data
iris_bunch = datasets.load_iris()
X = iris_bunch.data
y = iris_bunch.target
feature_names = iris_bunch.feature_names
target_names = iris_bunch.target_names

# Train/Test Split (80% train, 20% test, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling (Crucial for models like KNN, SVM, Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data loaded and preprocessed.")
print(f"Training samples: {X_train_scaled.shape[0]}")
print(f"Testing samples : {X_test_scaled.shape[0]}")
print()

# =============================================================================
# STEP 2: DEFINE MODELS TO COMPARE
# =============================================================================

# We create a dictionary of models with basic configurations.
# Setting random_state where applicable ensures reproducibility.
models = {
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": SVC(kernel='rbf', random_state=42),
    "Naive Bayes": GaussianNB()
}

# =============================================================================
# STEP 3: TRAIN AND EVALUATE EACH MODEL
# =============================================================================

results_list = []

for name, model in models.items():
    # 1. Train the model
    model.fit(X_train_scaled, y_train)
    
    # 2. Make predictions on the test set
    y_pred = model.predict(X_test_scaled)
    
    # 3. Calculate metrics
    # We use macro average for Precision, Recall, F1 to treat all classes equally
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')
    
    # Store results
    results_list.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1
    })

# Convert results to a pandas DataFrame for nice formatting
results_df = pd.DataFrame(results_list)

# Sort by Accuracy (descending), then by F1 Score
results_df = results_df.sort_values(by=["Accuracy", "F1 Score"], ascending=False).reset_index(drop=True)

# =============================================================================
# STEP 4: DISPLAY RESULTS
# =============================================================================

separator()
print("EVALUATION RESULTS (Sorted by Accuracy)")
separator()

# Format the dataframe to show percentages
formatted_df = results_df.copy()
for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
    formatted_df[col] = formatted_df[col].apply(lambda x: f"{x * 100:.2f}%")

# Print the table nicely
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 100)
pd.set_option('display.colheader_justify', 'center')
print(formatted_df.to_string(index=False))
print()


# =============================================================================
# STEP 5: VISUALIZE RESULTS
# =============================================================================

plt.figure(figsize=(12, 6))

# Melt the dataframe for Seaborn barplot
melted_df = pd.melt(results_df, id_vars="Model", var_name="Metric", value_name="Score")

sns.barplot(data=melted_df, x="Model", y="Score", hue="Metric", palette="viridis")

plt.title("Model Comparison on Iris Dataset", fontsize=14, fontweight="bold")
plt.ylim(0.8, 1.05) # Zoom in to highlight differences (Iris scores are usually very high)
plt.ylabel("Score")
plt.xticks(rotation=15)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

chart_path = "outputs/model_comparison/model_comparison_chart.png"
plt.savefig(chart_path, dpi=150)
plt.close()
print(f"[SAVED] Comparison chart to {chart_path}")
print()

# =============================================================================
# STEP 6: RECOMMENDATION
# =============================================================================

best_model_name = results_df.iloc[0]['Model']
best_acc = results_df.iloc[0]['Accuracy']

separator()
print("FINAL RECOMMENDATION")
separator()

print(f"Best Performing Model: {best_model_name.upper()}")
print(f"Accuracy: {best_acc * 100:.2f}%\n")

print("WHY IS THIS THE RECOMMENDATION?")
print("1. Performance: As seen in the table, many models perform exceptionally well on the Iris dataset.")
print("   The dataset is relatively simple and linearly separable for Setosa, with a slight overlap")
print("   between Versicolor and Virginica.")
print()
print("2. Simplicity vs Complexity: When multiple models achieve identical high accuracy (e.g., Logistic")
print("   Regression, SVM, and KNN often hit 90-96%+ on this seed), the recommendation leans toward:")
print("     - Logistic Regression: Excellent for simple, interpretable linear boundaries.")
print("     - Support Vector Machine (SVM): Powerful for maximizing the margin between overlapping classes.")
print("     - Random Forest: Robust, doesn't require scaling, and provides feature importance.")
print()
print(f"For this specific run, {best_model_name} achieved the top metrics.")
if best_model_name in ["Logistic Regression", "Support Vector Machine"]:
    print("These models are highly effective at drawing smooth boundaries through the Versicolor/Virginica overlap.")
elif best_model_name == "K-Nearest Neighbors":
    print("KNN does well by looking at local neighborhoods, which is effective given the tight clusters in Iris.")
elif best_model_name in ["Random Forest", "Decision Tree"]:
    print("Tree-based models excel at finding specific threshold rules (like 'petal length < 2.45') to separate classes.")

print("\nGENERAL ADVICE FOR IRIS:")
print("Because Iris is small and well-structured, almost any standard algorithm works well.")
print("Logistic Regression is often the preferred choice for a production baseline due to its speed,")
print("simplicity, and interpretability.")
