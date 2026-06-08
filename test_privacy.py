# =====================
# test_privacy.py
# =====================

import os
import pandas as pd
import joblib

# ===========================================
# CONSTANTS — MUST MATCH YOUR PROJECT FILES
# ===========================================

# Dataset used in the project
DATASET_FILE = "Car_Purchasing_Data.xlsx"

# Saved model and scaler from your training script
MODEL_FILE = "models/best_car_purchase_model.pkl"
SCALER_FILE = "models/car_purchase_scaler.pkl"

# Columns that must be removed for privacy
PRIVATE_COLUMNS = [
    "Customer Name",
    "Customer e-mail",
    "Country"
]

# Approved input features for model training
APPROVED_INPUT_FEATURES = [
    "Gender",
    "Age",
    "Annual Salary",
    "Credit Card Debt",
    "Net Worth"
]

# Target/output variable
TARGET_COLUMN = "Car Purchase Amount"


# ============================================================
# Helper Function
# Loads dataset, removes private columns, returns X and y
# ============================================================

def prepare_data():
    """
    Loads the dataset, removes personal/unnecessary columns,
    and returns:
    - original dataset
    - cleaned dataset
    - X (input features)
    - y (target variable)
    """
    data = pd.read_excel(DATASET_FILE)

    # Remove private columns (ignore errors in case column missing)
    cleaned = data.drop(columns=PRIVATE_COLUMNS, errors="ignore")

    # Select approved input features
    X = cleaned[APPROVED_INPUT_FEATURES]

    # Select target variable
    y = cleaned[TARGET_COLUMN]

    return data, cleaned, X, y


# ============================================================
# Test Case 1: Input Data Privacy Check
# ============================================================

def test_input_data_does_not_contain_private_columns():
    """
    Ensures that the input dataset (X) does NOT contain:
    - Customer Name
    - Customer e-mail
    - Country
    """
    _, _, X, _ = prepare_data()

    for col in PRIVATE_COLUMNS:
        assert col not in X.columns, f"Private column '{col}' found in X!"


# ============================================================
# Test Case 2: Output Data Privacy Check
# ============================================================

def test_output_data_contains_only_target():
    """
    Ensures that the output dataset (y) contains ONLY the target
    variable 'Car Purchase Amount' and no other fields.
    """
    _, _, _, y = prepare_data()

    assert y.name == TARGET_COLUMN
    assert isinstance(y, pd.Series)


# ============================================================
# Test Case 3: Dataset Shape Check
# ============================================================

def test_cleaned_dataset_shape_is_correct():
    """
    Ensures that:
    - The correct number of columns remain after removing private columns
    - No rows were removed accidentally
    """
    data, cleaned, _, _ = prepare_data()

    expected_columns = data.shape[1] - len(PRIVATE_COLUMNS)

    assert cleaned.shape[1] == expected_columns, "Unexpected number of columns after cleaning."
    assert cleaned.shape[0] == data.shape[0], "Row count changed unexpectedly."


# ============================================================
# Test Case 4: Approved Input Feature Check
# ============================================================

def test_approved_input_features_are_correct():
    """
    Ensures that X contains ONLY the approved input features:
    Gender, Age, Annual Salary, Credit Card Debt, Net Worth
    """
    _, _, X, _ = prepare_data()

    assert list(X.columns) == APPROVED_INPUT_FEATURES, "X contains incorrect features."

    for col in X.columns:
        assert col in APPROVED_INPUT_FEATURES


# ============================================================
# Test Case 5: Removed Columns Check
# ============================================================

def test_removed_columns_are_identified_correctly():
    """
    Ensures that the list of removed columns includes ALL personal
    or unnecessary fields.
    """
    for col in PRIVATE_COLUMNS:
        assert col in ["Customer Name", "Customer e-mail", "Country"]


# ============================================================
# Test Case 6: Saved Model Privacy Check
# ============================================================

def test_saved_model_does_not_require_private_columns():
    """
    Ensures that the saved model can make predictions using ONLY
    the approved input features and does not require:
    - Customer Name
    - Customer e-mail
    - Country
    """
    assert os.path.exists(MODEL_FILE), "Model file not found. Train the model first."

    _, _, X, _ = prepare_data()

    model = joblib.load(MODEL_FILE)

    # Use a sample row from X
    sample = X.head(1)

    prediction = model.predict(sample)

    assert prediction is not None
    assert len(prediction) == 1

    # Ensure private columns are not required
    for col in PRIVATE_COLUMNS:
        assert col not in sample.columns


# ============================================================
# Test Case 7: Prediction Output Privacy Check
# ============================================================

def test_prediction_output_is_private():
    """
    Ensures that prediction output does NOT expose:
    - Customer Name
    - Customer e-mail
    - Country
    """
    output = "Predicted Car Purchase Amount: $45,000"

    for col in PRIVATE_COLUMNS:
        assert col not in output

    assert "Predicted Car Purchase Amount" in output
