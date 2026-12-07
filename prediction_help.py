
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# 1. LOAD TRAINED MODEL AND COMPONENTS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "artifacts" / "model_data.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model_data = joblib.load(MODEL_PATH)

model = model_data["model"]
scaler = model_data["scaler"]
features = model_data["features"]
cols_to_scale = model_data["cols_to_scale"]


# ============================================================
# 2. PREPARE INPUT DATA
# ============================================================

def prepare_input(
    age,
    income,
    loan_amount,
    loan_tenure_months,
    avg_dpd_per_delinquency,
    delinquency_ratio,
    credit_utilization_ratio,
    num_open_accounts,
    residence_type,
    loan_purpose,
    loan_type
):

    # Calculate derived feature
    loan_to_income_ratio = (
        loan_amount / income if income > 0 else 0
    )

    # Construct input dictionary
    input_data = {

        "age": age,

        "loan_tenure_months": loan_tenure_months,

        "number_of_open_accounts": num_open_accounts,

        "credit_utilization_ratio": credit_utilization_ratio,

        # Match the column name expected by the saved scaler
        "loan_to_income_ratio": loan_to_income_ratio,

        "delinquency_ratio": delinquency_ratio,

        # Preserve the original artifact's column spelling
        "avg_dpd_per_deliquency": avg_dpd_per_delinquency,

        # Residence type encoding
        "residence_type_Owned": 1 if residence_type == "Owned" else 0,
        "residence_type_Rented": 1 if residence_type == "Rented" else 0,

        # Loan purpose encoding
        "loan_purpose_Education": 1 if loan_purpose == "Education" else 0,
        "loan_purpose_Home": 1 if loan_purpose == "Home" else 0,
        "loan_purpose_Personal": 1 if loan_purpose == "Personal" else 0,

        # Loan type encoding
        "loan_type_Unsecured": 1 if loan_type == "Unsecured" else 0,

        # Additional features expected by the training pipeline
        # These are placeholders from your original implementation.
        "number_of_dependants": 1,
        "years_at_current_address": 1,
        "zipcode": 1,
        "sanction_amount": 1,
        "processing_fee": 1,
        "gst": 1,
        "net_disbursement": 1,
        "principal_outstanding": 1,
        "bank_balance_at_application": 1,
        "number_of_closed_accounts": 1,
        "enquiry_count": 1
    }

    # Convert dictionary to DataFrame
    df = pd.DataFrame([input_data])

    # ========================================================
    # 3. VALIDATE REQUIRED SCALER COLUMNS
    # ========================================================

    missing_columns = [
        col for col in cols_to_scale
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns required by scaler: {missing_columns}"
        )

    # Scale numerical features
    df[cols_to_scale] = scaler.transform(
        df[cols_to_scale]
    )

    # ========================================================
    # 4. SELECT FEATURES IN TRAINING ORDER
    # ========================================================

    missing_features = [
        col for col in features
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features required by model: {missing_features}"
        )

    df = df[features]

    return df


# ============================================================
# 5. PREDICTION FUNCTION
# ============================================================

def predict(
    age,
    income,
    loan_amount,
    loan_tenure_months,
    avg_dpd_per_delinquency,
    delinquency_ratio,
    credit_utilization_ratio,
    num_open_accounts,
    residence_type,
    loan_purpose,
    loan_type
):

    input_df = prepare_input(
        age,
        income,
        loan_amount,
        loan_tenure_months,
        avg_dpd_per_delinquency,
        delinquency_ratio,
        credit_utilization_ratio,
        num_open_accounts,
        residence_type,
        loan_purpose,
        loan_type
    )

    probability, credit_score, rating = calculate_credit_score(
        input_df
    )

    return probability, credit_score, rating


# ============================================================
# 6. CALCULATE CREDIT SCORE
# ============================================================

def calculate_credit_score(
    input_df,
    base_score=300,
    scale_length=600
):

    # Logistic regression prediction
    x = (
        np.dot(input_df.values, model.coef_.T)
        + model.intercept_
    )

    # Calculate default probability
    default_probability = 1 / (1 + np.exp(-x))

    # Calculate non-default probability
    non_default_probability = 1 - default_probability

    # Convert probability into credit score (300-900)
    credit_score = (
        base_score
        + non_default_probability.flatten() * scale_length
    )

    # Determine credit rating
    def get_rating(score):

        if 300 <= score < 500:
            return "Poor"

        elif 500 <= score < 650:
            return "Average"

        elif 650 <= score < 750:
            return "Good"

        elif 750 <= score <= 900:
            return "Excellent"

        else:
            return "Undefined"

    rating = get_rating(credit_score[0])

    return (
        float(default_probability.flatten()[0]),
        int(credit_score[0]),
        rating
    )
