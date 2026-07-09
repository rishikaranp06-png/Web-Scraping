# =============================================================================
# FILE: 04_train_model.py
# STEP 4: Train Multiple ML Models & Select the Best One
# =============================================================================
# PURPOSE:
#   - Load the preprocessed training data
#   - Train 5 different classification models
#   - Compare their cross-validation accuracy
#   - Select and save the best-performing model
# =============================================================================
#
# WHAT IS CLASSIFICATION?
#   Classification means teaching a model to assign input data to a category.
#   Here, we want the model to learn: given 4 flower measurements -> predict species.
#
# WHAT IS CROSS-VALIDATION?
#   Instead of training once on 80% and testing on 20%, cross-validation:
#     - Splits the training data into 5 equal "folds"
#     - Trains on 4 folds, tests on the remaining 1 fold
#     - Repeats this 5 times (each fold gets to be the "test" once)
#     - Returns the AVERAGE accuracy across all 5 runs
#   This gives a more reliable accuracy estimate than a single train/test split.
# =============================================================================

import numpy as np            # For loading saved arrays
import pickle                 # For saving the trained model to a file
import os                     # For creating directories

# scikit-learn classifiers we will compare
from sklearn.linear_model    import LogisticRegression
from sklearn.tree            import DecisionTreeClassifier
from sklearn.ensemble        import RandomForestClassifier
from sklearn.svm             import SVC
from sklearn.neighbors       import KNeighborsClassifier

# Cross-validation utility
from sklearn.model_selection import cross_val_score
# cross_val_score -> performs k-fold cross-validation and returns accuracy per fold

# =============================================================================
# STEP 4.1: Load Preprocessed Data
# =============================================================================
# These files were saved by 03_preprocess.py using np.save()
# np.load() reads them back into numpy arrays

X_train = np.load("outputs/X_train_scaled.npy")   # Training features (scaled)
y_train = np.load("outputs/y_train.npy")           # Training labels

class_names = np.load("outputs/class_names.npy", allow_pickle=True)
# allow_pickle=True is needed when the array contains Python objects (like strings)

print("=" * 60)
print("PREPROCESSED DATA LOADED")
print("=" * 60)
print(f"  X_train shape : {X_train.shape}  -> {X_train.shape[0]} samples, {X_train.shape[1]} features")
print(f"  y_train shape : {y_train.shape}  -> {y_train.shape[0]} labels")
print(f"  Classes       : {list(class_names)}")

# =============================================================================
# STEP 4.2: Define Models to Compare
# =============================================================================
# We create a dictionary mapping model names to model instances.
# Each model uses different learning strategies:
#
#   LogisticRegression -> Learns a linear boundary between classes
#                        Fast, interpretable, good baseline
#
#   DecisionTreeClassifier -> Learns if-else rules (like a flowchart)
#                             Easy to visualize and interpret
#
#   RandomForestClassifier -> Builds MANY decision trees and averages them
#                             More accurate, less prone to overfitting
#
#   SVC (Support Vector Classifier) -> Finds the widest margin between classes
#                                      Works very well on small, clean datasets
#
#   KNeighborsClassifier -> Predicts based on the k nearest training points
#                           Simple but effective on well-scaled data

RANDOM_STATE = 42  # Fixed seed for reproducibility in models that use randomness

models = {
    "Logistic Regression" : LogisticRegression(max_iter=200, random_state=RANDOM_STATE),
    # max_iter=200 -> maximum iterations for the solver to converge
    # If you get a "ConvergenceWarning", increase max_iter

    "Decision Tree"       : DecisionTreeClassifier(random_state=RANDOM_STATE),
    # max_depth is not set -> tree can grow until leaves are pure

    "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    # n_estimators=100 -> build 100 trees (more trees = more accuracy, but slower)

    "SVM (RBF Kernel)"    : SVC(kernel='rbf', C=1.0, gamma='scale', random_state=RANDOM_STATE),
    # kernel='rbf' -> Radial Basis Function ? good for non-linear boundaries
    # C=1.0        -> regularization strength (higher = less regularization)
    # gamma='scale' -> kernel coefficient, auto-scaled

    "K-Nearest Neighbors" : KNeighborsClassifier(n_neighbors=5),
    # n_neighbors=5 -> use 5 nearest neighbors to vote on the class
    # No random_state needed ? this algorithm is deterministic
}

# =============================================================================
# STEP 4.3: Train & Evaluate Using Cross-Validation
# =============================================================================
# For each model:
#   1. Run 5-fold cross-validation on the training data
#   2. Collect mean accuracy and standard deviation
#   3. Store results for comparison

K_FOLDS = 5  # Number of folds in cross-validation

print("\n" + "=" * 60)
print(f"CROSS-VALIDATION RESULTS ({K_FOLDS}-Fold)")
print("=" * 60)
print(f"{'Model':<25} {'Mean Accuracy':>14} {'Std Dev':>10}")
print("-" * 55)

# Dictionary to store results
results = {}

for model_name, model_instance in models.items():
    # cross_val_score():
    #   estimator -> the model to evaluate
    #   X         -> feature data
    #   y         -> labels
    #   cv        -> number of folds
    #   scoring   -> metric to evaluate ('accuracy' = correct predictions / total)
    cv_scores = cross_val_score(
        estimator=model_instance,
        X=X_train,
        y=y_train,
        cv=K_FOLDS,
        scoring='accuracy'
    )
    # cv_scores is an array of 5 accuracy values (one per fold)

    mean_accuracy = cv_scores.mean()   # Average accuracy across all 5 folds
    std_deviation = cv_scores.std()    # Standard deviation (consistency of the model)

    results[model_name] = {
        "mean_accuracy" : mean_accuracy,
        "std_deviation" : std_deviation,
        "model"         : model_instance,
        "cv_scores"     : cv_scores
    }

    print(f"{model_name:<25} {mean_accuracy*100:>12.2f}%  ?{std_deviation*100:.2f}%")

# =============================================================================
# STEP 4.4: Select the Best Model
# =============================================================================
# We pick the model with the highest mean cross-validation accuracy.

best_model_name = max(results, key=lambda name: results[name]["mean_accuracy"])
# max() finds the key (model name) that has the highest mean_accuracy
# key=lambda -> custom comparison function

best_model_info = results[best_model_name]
best_model      = best_model_info["model"]
best_accuracy   = best_model_info["mean_accuracy"]

print("\n" + "=" * 60)
print(f"[BEST] BEST MODEL: {best_model_name}")
print(f"   Cross-Validation Accuracy: {best_accuracy*100:.2f}%")
print("=" * 60)

# =============================================================================
# STEP 4.5: Retrain Best Model on Full Training Data
# =============================================================================
# Cross-validation trains on SUBSETS of training data.
# Now we retrain the best model on the FULL training set
# to give it the most data before final evaluation.

best_model.fit(X_train, y_train)
# .fit() is the training step ? the model learns from the data
# X_train -> feature matrix (what the model learns from)
# y_train -> labels (what the model tries to predict)

print(f"\n[OK] '{best_model_name}' retrained on full training set ({X_train.shape[0]} samples)")

# =============================================================================
# STEP 4.6: Save the Trained Model
# =============================================================================
# pickle is Python's built-in library for saving Python objects to files.
# We save the model as a .pkl file so we can load it later for predictions.

os.makedirs("outputs", exist_ok=True)

model_save_path = "outputs/best_model.pkl"

with open(model_save_path, 'wb') as model_file:
    # 'wb' = write in binary mode (required for pickle)
    pickle.dump(best_model, model_file)
    # pickle.dump(object, file) -> serializes the model and writes it to the file

print(f"\n[SAVE] Model saved to: {model_save_path}")

# Also save the model name for reference in later scripts
model_name_path = "outputs/best_model_name.txt"
with open(model_name_path, 'w') as f:
    f.write(best_model_name)

print(f"[SAVE] Model name saved to: {model_name_path}")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("ALL MODELS SUMMARY")
print("=" * 60)
for name, info in sorted(results.items(), key=lambda x: x[1]["mean_accuracy"], reverse=True):
    marker = " [BEST] <- BEST" if name == best_model_name else ""
    print(f"  {name:<25} {info['mean_accuracy']*100:.2f}%{marker}")

print("\n[OK] Step 4 Complete: Best model trained and saved!")
print("   -> Next: Run 05_evaluate.py to evaluate on the test set")
