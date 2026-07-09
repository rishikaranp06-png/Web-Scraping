# =============================================================================
# FILE: 03_preprocess.py
# STEP 3: Data Preprocessing & Train/Test Split
# =============================================================================
# PURPOSE:
#   - Separate features (X) from the target label (y)
#   - Encode the text species labels into numbers (required by scikit-learn)
#   - Split data into training set and test set
#   - Scale features using StandardScaler for better model performance
#   - Save processed data for use in the training script
# =============================================================================

import pandas as pd          # For loading and working with the dataset
import numpy as np           # For numerical operations
from sklearn.preprocessing import LabelEncoder, StandardScaler
# LabelEncoder  -> converts text labels (species names) into integers (0, 1, 2)
# StandardScaler -> scales features to have mean=0 and std=1

from sklearn.model_selection import train_test_split
# train_test_split -> splits dataset into training and testing portions

import os  # For creating directories

# Create output directory for saving processed data
os.makedirs("outputs", exist_ok=True)

# =============================================================================
# STEP 3.1: Load the Dataset
# =============================================================================

df = pd.read_csv("data/iris.csv")

# Standardize column names (lowercase, underscores)
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

print("=" * 60)
print("DATASET LOADED")
print("=" * 60)
print(f"Shape: {df.shape}")
print(df.head(3))

# =============================================================================
# STEP 3.2: Separate Features (X) and Target (y)
# =============================================================================
# X = the input features the model learns FROM (measurements)
# y = the output label the model tries to PREDICT (species)
#
# This separation is fundamental in supervised machine learning.

feature_columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
target_column   = 'species'

# X contains all 4 measurement columns ? shape: (150, 4)
X = df[feature_columns]

# y contains only the species column ? shape: (150,)
y = df[target_column]

print("\n" + "=" * 60)
print("FEATURES (X) ? First 3 rows")
print("=" * 60)
print(X.head(3))

print("\n" + "=" * 60)
print("TARGET (y) ? First 10 values")
print("=" * 60)
print(y.head(10).values)

# =============================================================================
# STEP 3.3: Encode Target Labels
# =============================================================================
# Machine learning models work with numbers, not text strings.
# LabelEncoder converts:
#   'Iris-setosa'     -> 0
#   'Iris-versicolor' -> 1
#   'Iris-virginica'  -> 2
# (The exact number assigned depends on alphabetical order.)

label_encoder = LabelEncoder()  # Create an instance of LabelEncoder
y_encoded = label_encoder.fit_transform(y)
# fit_transform() does two things:
#   .fit()      -> learns the unique classes from y
#   .transform() -> converts each class name to its integer code

# See what mapping was created
print("\n" + "=" * 60)
print("LABEL ENCODING MAPPING")
print("=" * 60)
for class_name, class_code in zip(label_encoder.classes_, range(len(label_encoder.classes_))):
    print(f"  '{class_name}' -> {class_code}")

print(f"\nOriginal y (first 10): {list(y.head(10))}")
print(f"Encoded y  (first 10): {list(y_encoded[:10])}")

# =============================================================================
# STEP 3.4: Train/Test Split
# =============================================================================
# We split the dataset into two parts:
#   Training set (80%) -> the model learns patterns from this data
#   Test set     (20%) -> we test how well the model generalizes to NEW data
#
# IMPORTANT: The model NEVER sees the test set during training.
# This simulates real-world usage where the model gets unseen data.

RANDOM_STATE = 42
# random_state=42 is a fixed seed for reproducibility.
# It ensures we always get the same split whenever we run the script.
# (Without it, the split would be different each time.)

TEST_SIZE = 0.2
# 0.2 = 20% of data goes to the test set
# 0.8 = 80% of data goes to the training set

X_train, X_test, y_train, y_test = train_test_split(
    X,                    # Feature matrix
    y_encoded,            # Encoded target labels
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_encoded    # Ensures proportional class distribution in both sets
    # stratify -> without this, one split might have more of one species than another
    #            this ensures the split is balanced (same ratio as the original data)
)

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)
print(f"  Training samples : {X_train.shape[0]} ({int(TEST_SIZE*100)}% removed -> {int((1-TEST_SIZE)*100)}% of data)")
print(f"  Test samples     : {X_test.shape[0]}  ({int(TEST_SIZE*100)}% of data)")
print(f"  Feature columns  : {X_train.shape[1]}")

# Show class distribution in training and test sets
print("\n  Class distribution in Training Set:")
unique, counts = np.unique(y_train, return_counts=True)
for cls, cnt in zip(label_encoder.classes_, counts):
    print(f"    {cls}: {cnt} samples")

print("\n  Class distribution in Test Set:")
unique, counts = np.unique(y_test, return_counts=True)
for cls, cnt in zip(label_encoder.classes_, counts):
    print(f"    {cls}: {cnt} samples")

# =============================================================================
# STEP 3.5: Feature Scaling (Standardization)
# =============================================================================
# StandardScaler transforms each feature so that:
#   - Mean (average)            = 0
#   - Standard Deviation (std)  = 1
#
# WHY DO WE SCALE?
#   Different features have different ranges:
#     sepal_length: 4.3 to 7.9
#     petal_width:  0.1 to 2.5
#   If we don't scale, features with larger values can dominate the model
#   and make it biased. Scaling puts all features on equal footing.
#
# IMPORTANT RULE: Fit the scaler ONLY on training data!
#   - We use fit_transform() on X_train (learns mean & std from training data)
#   - We use transform() ONLY on X_test (applies the same scale WITHOUT re-learning)
#   - This prevents "data leakage" ? test data should not influence any
#     calculation used during training.

scaler = StandardScaler()  # Create an instance of the scaler

# Fit on training data AND transform it
# fit()      -> calculates mean and std of each feature in X_train
# transform() -> subtracts mean and divides by std
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data using the SAME mean/std learned from training data
# We do NOT fit again ? that would be data leakage!
X_test_scaled = scaler.transform(X_test)

print("\n" + "=" * 60)
print("FEATURE SCALING (StandardScaler)")
print("=" * 60)
print("Before scaling (Training set ? first 3 rows):")
print(X_train.values[:3])

print("\nAfter scaling (Training set ? first 3 rows):")
print(X_train_scaled[:3].round(3))

print("\nScaler learned (from training data):")
for feature, mean_val, std_val in zip(feature_columns, scaler.mean_, scaler.scale_):
    print(f"  {feature:15s} -> mean={mean_val:.3f}, std={std_val:.3f}")

# =============================================================================
# STEP 3.6: Save Processed Data
# =============================================================================
# We save the processed arrays to files so the training script can load them
# directly without re-running preprocessing each time.

np.save("outputs/X_train_scaled.npy", X_train_scaled)
np.save("outputs/X_test_scaled.npy",  X_test_scaled)
np.save("outputs/y_train.npy",        y_train)
np.save("outputs/y_test.npy",         y_test)
# np.save() saves a numpy array to a .npy binary file
# These can be loaded later with np.load()

# Also save the class names so we can display them in predictions
np.save("outputs/class_names.npy", label_encoder.classes_)

print("\n" + "=" * 60)
print("SAVED PROCESSED DATA TO outputs/")
print("=" * 60)
print("  [OK] outputs/X_train_scaled.npy")
print("  [OK] outputs/X_test_scaled.npy")
print("  [OK] outputs/y_train.npy")
print("  [OK] outputs/y_test.npy")
print("  [OK] outputs/class_names.npy")

print("\n[OK] Step 3 Complete: Preprocessing done!")
print("   -> Next: Run 04_train_model.py to train the ML model")
