# =============================================================================
# FILE: predict_new_flower.py
# PURPOSE: Accept real user input (sepal/petal measurements) and predict the
#          Iris species using the trained Random Forest model
# =============================================================================
#
# HOW THIS SCRIPT WORKS:
# ----------------------
# 1. Rebuild the full ML pipeline (load → encode → split → scale → train)
#    This ensures the model and scaler are identical to evaluation
# 2. Run a DEMO section — predicts 5 pre-defined flower measurements
#    (so you can see results without typing anything)
# 3. Run an INTERACTIVE section — asks YOU to type in measurements
#    and predicts the species in real-time
#
# WHAT DOES "PREDICT A NEW FLOWER" MEAN?
# ----------------------------------------
# The model learned from 120 training samples.
# A "new flower" is any set of 4 measurements the model has NEVER seen.
# It could be:
#   - A real flower you just measured in a garden
#   - Hypothetical measurements to explore the decision boundary
#   - A student testing if the model works
#
# The model will:
#   1. Scale the new measurements (using the SAME scaler fit on training data)
#   2. Pass them through all 100 trees
#   3. Each tree votes for a species
#   4. Majority vote = predicted species
#   5. Report the species name AND confidence level
#
# =============================================================================

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------

from sklearn import datasets
# For loading the built-in Iris dataset.

from sklearn.model_selection import train_test_split
# For splitting data into training and test sets.

from sklearn.preprocessing import LabelEncoder, StandardScaler
# LabelEncoder  -> converts 'setosa'/'versicolor'/'virginica' to 0/1/2
# StandardScaler-> scales features to mean=0, std=1

from sklearn.ensemble import RandomForestClassifier
# The Random Forest model — ensemble of 100 decision trees.

import pandas as pd    # For creating DataFrames for display
import numpy as np     # For array operations

import matplotlib
matplotlib.use("Agg")              # Non-interactive backend for plot saving
import matplotlib.pyplot as plt    # For bar chart visualization
import matplotlib.patches as mpatches  # For custom legend patches

import os
os.makedirs("outputs/user_predictions", exist_ok=True)


# =============================================================================
# UTILITY: Print separator line
# =============================================================================

def separator(char="=", width=65):
    """Print a separator line."""
    print(char * width)


# =============================================================================
# STEP 1-6: REBUILD THE FULL ML PIPELINE
# =============================================================================
# We reproduce the EXACT same pipeline as previous scripts.
# random_state=42 guarantees the same train/test split and model every time.
# This is critical — the scaler MUST be identical so new inputs are scaled
# the same way as training data.

# --- Load ---
iris_bunch = datasets.load_iris()
# load_iris() returns a Bunch object with .data, .target, .feature_names, etc.

feature_columns = list(iris_bunch.feature_names)
# ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

iris_df = pd.DataFrame(
    data=iris_bunch.data,
    columns=feature_columns
)
iris_df['species'] = [
    iris_bunch.target_names[code] for code in iris_bunch.target
]

# --- Separate X and y ---
X = iris_df[feature_columns]
y = iris_df['species']

# --- Encode labels ---
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
# Learns: setosa->0, versicolor->1, virginica->2
# label_encoder.classes_ = ['setosa', 'versicolor', 'virginica']

# --- Train / test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,     # Fixed seed = same split every run
    stratify=y_encoded
)

# --- Fit scaler on training data ONLY ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
# .fit() -> learns mean and std from training data
# .transform() -> applies z = (x - mean) / std
# IMPORTANT: We ONLY fit on training data to avoid data leakage

X_test_scaled = scaler.transform(X_test)
# Apply SAME scaling to test data (no re-fitting)

# --- Train the Random Forest model ---
model = RandomForestClassifier(
    n_estimators=100,
    criterion='gini',
    max_features='sqrt',
    bootstrap=True,
    oob_score=True,
    n_jobs=-1,
    random_state=42
)
model.fit(X_train_scaled, y_train)
# Trains 100 decision trees on 120 scaled training samples.
# After this line, model.estimators_ holds all 100 trained trees.

# Store dataset feature ranges for validation (min and max of each feature)
feature_ranges = {
    col: (float(iris_df[col].min()), float(iris_df[col].max()))
    for col in feature_columns
}
# Dictionary comprehension: for each feature column,
# store a (min, max) tuple from the full dataset.
# Used to warn users if they enter unrealistic measurements.

separator()
print("IRIS FLOWER SPECIES PREDICTOR")
print("Powered by Random Forest (100 trees)")
separator()
print(f"\n  Model trained on : {X_train_scaled.shape[0]} samples")
print(f"  OOB accuracy     : {model.oob_score_ * 100:.2f}%")
print(f"  Features used    : {', '.join(feature_columns)}")
print(f"  Species classes  : {', '.join(label_encoder.classes_)}")


# =============================================================================
# CORE FUNCTION: predict_species()
# =============================================================================
#
# This function is the heart of the script.
# It takes 4 measurements, runs them through the full pipeline,
# and returns the predicted species with confidence.
#
# PARAMETERS:
#   sepal_length (float) -> sepal length in cm
#   sepal_width  (float) -> sepal width  in cm
#   petal_length (float) -> petal length in cm
#   petal_width  (float) -> petal width  in cm
#
# RETURNS:
#   A dictionary with:
#     'species'       -> predicted species name (string)
#     'confidence'    -> fraction of trees that voted for this class (float)
#     'all_probs'     -> voting fractions for ALL 3 classes (list)
#     'scaled_input'  -> the scaled version of the input (numpy array)
#     'raw_input'     -> original unscaled measurements (list)

def predict_species(sepal_length, sepal_width, petal_length, petal_width):
    """
    Predict the Iris species from 4 flower measurements.
    Returns a dict with the prediction and confidence scores.
    """

    # -------------------------------------------------------
    # A: Package the 4 measurements into a NumPy array
    # -------------------------------------------------------
    raw_measurements = [sepal_length, sepal_width, petal_length, petal_width]
    # A Python list with the 4 user-provided measurements

    input_df = pd.DataFrame([raw_measurements], columns=feature_columns)
    # pd.DataFrame([...], columns=feature_columns):
    #   Wraps the 4 measurements in a DataFrame with NAMED columns.
    #   Column names must EXACTLY match what the scaler was fitted on.
    #   This avoids sklearn's "X does not have valid feature names" warning.
    #   Shape: (1 row × 4 columns) — one flower, four features.

    # -------------------------------------------------------
    # B: Scale the input using the SAME scaler fitted on training data
    # -------------------------------------------------------
    scaled_input = scaler.transform(input_df)
    # CRITICAL: We use .transform() (not .fit_transform()) here.
    # This applies the TRAINING mean and std to the new input:
    #   z = (new_value - training_mean) / training_std
    #
    # WHY use training mean/std?
    # The model was TRAINED on data scaled with training statistics.
    # If we scale new data differently, the model sees values it
    # doesn't understand, and predictions will be wrong.
    #
    # Think of it like: a ruler must have the same units each time.

    # -------------------------------------------------------
    # C: Get the hard class prediction (majority vote)
    # -------------------------------------------------------
    predicted_code = model.predict(scaled_input)[0]
    # model.predict(scaled_input):
    #   - Passes scaled_input through ALL 100 trees
    #   - Each tree casts a vote (0, 1, or 2)
    #   - Returns the class with the MOST votes as an integer
    #   - Returns an array [class_code] — we index [0] to get the scalar
    #
    # predicted_code is now a single integer: 0, 1, or 2

    # -------------------------------------------------------
    # D: Get the soft probability predictions (tree vote fractions)
    # -------------------------------------------------------
    probabilities = model.predict_proba(scaled_input)[0]
    # model.predict_proba(scaled_input):
    #   - Counts what FRACTION of the 100 trees voted for each class
    #   - Returns a 2D array of shape (1, 3):
    #       [P(setosa), P(versicolor), P(virginica)]
    #   - [0] selects the first (and only) row → 1D array of 3 values
    #
    # e.g., probabilities = [0.0, 0.07, 0.93]
    # means 0% setosa, 7% versicolor, 93% virginica

    # -------------------------------------------------------
    # E: Convert integer class code back to species name
    # -------------------------------------------------------
    predicted_name = label_encoder.inverse_transform([predicted_code])[0]
    # label_encoder.inverse_transform([predicted_code]):
    #   Reverses the encoding: 0->'setosa', 1->'versicolor', 2->'virginica'
    #   Must pass a list [predicted_code], not a bare integer
    #   Returns a list → [0] gets the single string value

    # -------------------------------------------------------
    # F: Extract the confidence score for the predicted class
    # -------------------------------------------------------
    confidence = probabilities[predicted_code]
    # probabilities is indexed by class code (0, 1, or 2)
    # probabilities[predicted_code] gives the winning class's vote fraction
    # e.g., if predicted_code=2, we get probabilities[2] = 0.93

    return {
        'species':     predicted_name,
        'confidence':  confidence,
        'all_probs':   probabilities,
        'scaled_input': scaled_input,
        'raw_input':   raw_measurements
    }


# =============================================================================
# CORE FUNCTION: display_prediction()
# =============================================================================
# Nicely prints and visualizes a prediction result.
# Takes the dict returned by predict_species() and a label/title.

def display_prediction(result, flower_label="New Flower"):
    """Display prediction results with formatted output and confidence bar."""

    species     = result['species']
    # The predicted species name: 'setosa', 'versicolor', or 'virginica'

    confidence  = result['confidence']
    # Fraction of trees that voted for the winning class (0.0 to 1.0)

    all_probs   = result['all_probs']
    # Array of 3 vote fractions for all classes

    raw         = result['raw_input']
    # Original unscaled measurements entered by the user

    # Species-specific emoji and color for display
    species_info = {
        'setosa':     {'icon': '[SETOSA]',     'color': 'red',   'hex': '#E74C3C'},
        'versicolor': {'icon': '[VERSICOLOR]', 'color': 'blue',  'hex': '#3498DB'},
        'virginica':  {'icon': '[VIRGINICA]',  'color': 'green', 'hex': '#2ECC71'},
    }
    info = species_info.get(species, {'icon': '[UNKNOWN]', 'color': 'gray', 'hex': '#95A5A6'})

    separator("-")
    print(f"  {flower_label}")
    separator("-")

    # Display the 4 measurements
    print(f"\n  INPUT MEASUREMENTS:")
    short_names = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]
    for name, val in zip(short_names, raw):
        min_val, max_val = feature_ranges[feature_columns[short_names.index(name)]]
        # Check if value is within known dataset range
        range_note = ""
        if val < min_val:
            range_note = f"  [NOTE: below dataset min of {min_val}cm]"
        elif val > max_val:
            range_note = f"  [NOTE: above dataset max of {max_val}cm]"
        print(f"    {name:<14}: {val:.1f} cm{range_note}")

    # Display the prediction
    print(f"\n  PREDICTION:")
    print(f"    Species    : {info['icon']} {species.upper()}")
    print(f"    Confidence : {confidence * 100:.1f}%  "
          f"({'HIGH' if confidence >= 0.8 else 'MEDIUM' if confidence >= 0.6 else 'LOW'})")

    # Show how all 3 classes voted (ASCII bar chart)
    print(f"\n  VOTING BREAKDOWN (out of 100 trees):")
    for class_code, class_name in enumerate(label_encoder.classes_):
        prob = all_probs[class_code]
        votes = int(prob * 100)
        bar_filled = "#" * votes
        bar_empty  = "." * (100 - votes)
        marker = " <-- WINNER" if class_name == species else ""
        print(f"    {class_name:<12}: [{bar_filled[:30]}{bar_empty[:max(0,30-votes)]}] "
              f"{votes:>3}/100 trees{marker}")
        # We limit bar to 30 chars for display — votes/100 scaled to /30

    # Confidence interpretation
    print(f"\n  INTERPRETATION:")
    if confidence >= 0.95:
        print(f"    The model is VERY CONFIDENT this is {species}.")
        print(f"    {confidence*100:.0f}% of trees agree — very clear classification.")
    elif confidence >= 0.80:
        print(f"    The model is CONFIDENT this is {species}.")
        print(f"    {confidence*100:.0f}% of trees agree — reliable prediction.")
    elif confidence >= 0.60:
        print(f"    The model is MODERATELY CONFIDENT this is {species}.")
        print(f"    Only {confidence*100:.0f}% of trees agree — borderline case.")
    else:
        print(f"    LOW CONFIDENCE ({confidence*100:.0f}%). This may be a borderline flower.")
        print(f"    Consider double-checking measurements.")


def save_prediction_chart(result, flower_label, filename):
    """
    Save a bar chart showing the tree voting breakdown for a prediction.
    """
    all_probs = result['all_probs']
    species   = result['species']
    raw       = result['raw_input']

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    fig.suptitle(
        f"Prediction: {flower_label}\nPredicted Species: {species.upper()}  "
        f"({result['confidence']*100:.1f}% confidence)",
        fontsize=13, fontweight='bold'
    )

    # LEFT: Voting distribution bar chart
    ax_votes = axes[0]
    colors = ['#E74C3C', '#3498DB', '#2ECC71']   # Red, Blue, Green

    bars = ax_votes.bar(
        label_encoder.classes_,
        [p * 100 for p in all_probs],   # Convert fraction to vote count (out of 100)
        color=colors,
        alpha=0.85,
        edgecolor='white',
        linewidth=1.2,
        width=0.5
    )
    # Add count labels on top of each bar
    for bar, prob in zip(bars, all_probs):
        votes = int(prob * 100)
        ax_votes.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{votes}/100\n({prob*100:.0f}%)",
            ha='center', va='bottom',
            fontsize=10, fontweight='bold'
        )

    # Highlight the winning bar with a border
    winning_idx = list(label_encoder.classes_).index(species)
    bars[winning_idx].set_edgecolor('#2C3E50')
    bars[winning_idx].set_linewidth(3)

    ax_votes.set_title("Tree Voting Distribution\n(out of 100 trees)",
                       fontsize=11, fontweight='bold')
    ax_votes.set_xlabel("Species", fontsize=10)
    ax_votes.set_ylabel("Number of Trees Voting", fontsize=10)
    ax_votes.set_ylim(0, 115)
    ax_votes.grid(axis='y', alpha=0.3)
    ax_votes.spines['top'].set_visible(False)
    ax_votes.spines['right'].set_visible(False)

    # RIGHT: Input measurements vs dataset ranges
    ax_ranges = axes[1]
    short_names = ['Sepal\nLength', 'Sepal\nWidth', 'Petal\nLength', 'Petal\nWidth']

    # For each feature, draw the dataset range as a gray box,
    # then mark the user's input as a colored dot
    for i, (col, short_name, user_val) in enumerate(
            zip(feature_columns, short_names, raw)):

        min_val, max_val = feature_ranges[col]
        range_span = max_val - min_val

        # Gray background bar for the full feature range
        ax_ranges.barh(
            i, range_span,
            left=min_val,
            height=0.4,
            color='#BDC3C7',
            alpha=0.5,
            label='Dataset range' if i == 0 else None
        )
        # User's value as a red/blue/green dot
        ax_ranges.scatter(
            user_val, i,
            color=colors[winning_idx],
            s=200, zorder=5,
            edgecolor='white', linewidth=1.5,
            label='Your input' if i == 0 else None
        )
        # Min/max labels
        ax_ranges.text(min_val - 0.05, i, f'{min_val:.1f}',
                       ha='right', va='center', fontsize=7.5, color='#7F8C8D')
        ax_ranges.text(max_val + 0.05, i, f'{max_val:.1f}',
                       ha='left',  va='center', fontsize=7.5, color='#7F8C8D')
        # User value label
        ax_ranges.text(user_val, i + 0.28, f'{user_val:.1f}',
                       ha='center', va='bottom', fontsize=9,
                       fontweight='bold', color=colors[winning_idx])

    ax_ranges.set_yticks(range(len(short_names)))
    ax_ranges.set_yticklabels(short_names, fontsize=10)
    ax_ranges.set_title("Your Input vs Dataset Range\n(gray bar = full dataset range)",
                        fontsize=11, fontweight='bold')
    ax_ranges.set_xlabel("Value (cm)", fontsize=10)
    ax_ranges.legend(fontsize=9, loc='lower right')
    ax_ranges.grid(axis='x', alpha=0.3)
    ax_ranges.spines['top'].set_visible(False)
    ax_ranges.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [SAVED] {filename}")


# =============================================================================
# INPUT VALIDATION FUNCTION
# =============================================================================

def validate_measurement(value_str, feature_name):
    """
    Try to convert the user's string input to a float.
    Returns (float_value, error_message).
    If conversion fails, returns (None, error_str).
    """
    try:
        value = float(value_str)
        # float() converts a string like "5.1" to the floating-point number 5.1
        # Raises ValueError if the string is not a valid number

        if value <= 0:
            return None, f"'{feature_name}' must be a POSITIVE number (got {value})"
        # Flower measurements cannot be negative or zero

        if value > 30:
            # Upper sanity limit — no real Iris flower measurement exceeds 30cm
            return None, f"'{feature_name}' seems unrealistically large ({value}cm). Expected < 30cm"

        return value, None
        # Return the valid float and no error message

    except ValueError:
        # Raised when float() cannot parse the string (e.g., "abc", "", "5.1.2")
        return None, f"'{value_str}' is not a valid number. Please enter a decimal like 5.1"


# =============================================================================
# DEMO SECTION — Predict 5 well-known example flowers
# =============================================================================
# These are real measurements from the Iris dataset (with known species).
# We use them to demonstrate the predictor WITHOUT requiring user input.

separator()
print("DEMO SECTION — 5 Example Flower Predictions")
separator()

demo_flowers = [
    # (sepal_len, sepal_wid, petal_len, petal_wid, known_species)
    (5.1, 3.5, 1.4, 0.2, "Known: Setosa"),
    (4.9, 3.0, 1.4, 0.2, "Known: Setosa"),
    (5.9, 3.0, 4.2, 1.5, "Known: Versicolor"),
    (6.3, 2.8, 5.1, 1.5, "Known: Versicolor/Virginica borderline"),
    (6.7, 3.1, 5.6, 2.4, "Known: Virginica"),
]
# A list of tuples — each has the 4 measurements + a label string
# The 4th entry (6.3, 2.8, 5.1, 1.5) is deliberately borderline
# to show how the model handles uncertain cases

for sl, sw, pl, pw, known in demo_flowers:
    # Unpack each tuple into individual variables
    result = predict_species(sl, sw, pl, pw)
    # Call our core prediction function with the 4 measurements

    match_str = "[MATCH]" if known.split(": ")[1].lower() in result['species'] else "[CHECK]"
    display_prediction(result, flower_label=f"Demo — {known} {match_str}")
    print()

# Save a chart for the last demo flower (virginica)
save_prediction_chart(
    predict_species(6.7, 3.1, 5.6, 2.4),
    flower_label="Demo Flower (Virginica)",
    filename="outputs/user_predictions/demo_prediction_chart.png"
)


# =============================================================================
# INTERACTIVE SECTION — Accept real user input from the terminal
# =============================================================================
#
# input() is Python's built-in function to read a line of text from the user.
# It takes a prompt string (shown to the user) and PAUSES execution
# until the user types something and presses Enter.
# It ALWAYS returns a string — we must convert to float manually.

separator()
print("INTERACTIVE SECTION — Predict YOUR Flower")
separator()
print("\n  Enter the 4 measurements of an Iris flower below.")
print("  All measurements are in centimeters (cm).")
print("  Press Ctrl+C at any time to quit.\n")

# Define the prompts and field names
input_fields = [
    ("Sepal Length", "sepal length (cm)", "4.3 to 7.9 cm"),
    ("Sepal Width",  "sepal width (cm)",  "2.0 to 4.4 cm"),
    ("Petal Length", "petal length (cm)", "1.0 to 6.9 cm"),
    ("Petal Width",  "petal width (cm)",  "0.1 to 2.5 cm"),
]
# List of tuples: (display name, feature column name, typical range hint)

try:
    user_values = []   # Will hold the 4 validated float measurements

    for display_name, col_name, range_hint in input_fields:
        # Loop through each of the 4 features and ask for input

        while True:
            # Keep asking until the user provides a valid number
            # while True: is an infinite loop that we break out of
            # only when we have a valid value

            user_input_str = input(f"  Enter {display_name} ({range_hint}): ")
            # input() displays the prompt, then waits for the user to type.
            # Returns a string (e.g., "5.1") even if the user types a number.

            validated_value, error_msg = validate_measurement(
                user_input_str, display_name
            )
            # Call our validation function to check if input is a valid positive float

            if error_msg:
                # If there was an error, print it and loop again
                print(f"  [ERROR] {error_msg}. Please try again.")
            else:
                # Valid input — add to our list and move to the next field
                user_values.append(validated_value)
                break   # break exits the while True loop

    # All 4 values collected — make the prediction
    print()
    separator()
    print("PREDICTION RESULT")
    separator()

    user_result = predict_species(*user_values)
    # *user_values unpacks the list [sl, sw, pl, pw] as 4 separate arguments
    # Equivalent to: predict_species(user_values[0], user_values[1], ...)

    display_prediction(user_result, flower_label="Your Flower")

    # Save a chart for the user's prediction
    filename = "outputs/user_predictions/user_prediction_chart.png"
    save_prediction_chart(
        user_result,
        flower_label="Your Iris Flower",
        filename=filename
    )

    print(f"\n  Chart saved to: {filename}")

    # Final species description
    print(f"\n" + "=" * 65)
    print(f"  ABOUT {user_result['species'].upper()}")
    print("=" * 65)

    species_descriptions = {
        'setosa': (
            "  Iris Setosa is the smallest and most distinctive species.\n"
            "  It has very small petals (< 2cm long) making it trivially\n"
            "  separable from the other two species.\n"
            "  Native to: Arctic regions (Alaska, Siberia)"
        ),
        'versicolor': (
            "  Iris Versicolor (Blue Flag) has medium-sized features.\n"
            "  It overlaps with Virginica in petal measurements, making\n"
            "  it the hardest to distinguish from Virginica.\n"
            "  Native to: Eastern North America"
        ),
        'virginica': (
            "  Iris Virginica is the largest species with the biggest petals.\n"
            "  Petal length often exceeds 5cm. It overlaps slightly\n"
            "  with Versicolor in the 4.5-5.5cm petal length range.\n"
            "  Native to: Eastern United States"
        )
    }
    print(species_descriptions.get(user_result['species'], "  No description available."))

except KeyboardInterrupt:
    # Ctrl+C raises KeyboardInterrupt — we catch it gracefully
    print("\n\n  [EXITED] Prediction cancelled by user.")
except EOFError:
    # EOFError is raised when input() hits end-of-file (e.g., piped input)
    # This happens when the script is run non-interactively (like in CI/CD)
    print("\n\n  [NOTE] No interactive input detected (non-interactive mode).")
    print("  To predict a flower interactively, run this script in a terminal:")
    print("  > python src/predict_new_flower.py")

separator()
print("HOW TO USE THIS PREDICTOR")
separator()
print("""
  QUICK REFERENCE — Typical measurements per species:

  Species       Sepal L  Sepal W  Petal L  Petal W
  -------------------------------------------------
  Setosa        ~5.0 cm  ~3.4 cm  ~1.5 cm  ~0.3 cm
  Versicolor    ~5.9 cm  ~2.8 cm  ~4.3 cm  ~1.3 cm
  Virginica     ~6.6 cm  ~3.0 cm  ~5.6 cm  ~2.0 cm

  TRY THESE MEASUREMENTS TO TEST THE MODEL:
  1. Setosa     : 5.1, 3.5, 1.4, 0.2  (very confident)
  2. Versicolor : 5.7, 2.9, 4.2, 1.3  (confident)
  3. Virginica  : 6.5, 3.0, 5.5, 1.8  (confident)
  4. Borderline : 6.3, 2.8, 5.1, 1.5  (uncertain — tries versicolor/virginica)

  HOW THE PREDICTION WORKS:
  1. Your 4 measurements are validated and packaged into a NumPy array
  2. The array is scaled using training data's mean and std (StandardScaler)
  3. All 100 trees in the Random Forest each cast a vote
  4. The species with the most votes (majority) is returned
  5. The vote fraction is displayed as "confidence"
""")
print("[OK] Predictor ready! Run this script in a terminal to try it.")
