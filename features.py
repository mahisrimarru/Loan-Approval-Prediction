"""Feature engineering shared by training and Streamlit inference."""
import pandas as pd

RAW_FEATURES = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area"
]

TARGET = "Loan_Status"


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return model features in a stable order; safe for one row or many rows."""
    data = frame.copy()

    # Some versions of the public dataset encode 3+ dependents as a string.
    if "Dependents" in data.columns:
        data["Dependents"] = data["Dependents"].replace({"3+": "3"})

    # Ensure all expected columns exist and preserve their order.
    for column in RAW_FEATURES:
        if column not in data.columns:
            data[column] = pd.NA
    data = data[RAW_FEATURES].copy()

    data["ApplicantIncome"] = pd.to_numeric(data["ApplicantIncome"], errors="coerce")
    data["CoapplicantIncome"] = pd.to_numeric(data["CoapplicantIncome"], errors="coerce")
    data["LoanAmount"] = pd.to_numeric(data["LoanAmount"], errors="coerce")
    data["Loan_Amount_Term"] = pd.to_numeric(data["Loan_Amount_Term"], errors="coerce")
    data["Credit_History"] = pd.to_numeric(data["Credit_History"], errors="coerce")

    data["TotalIncome"] = data["ApplicantIncome"] + data["CoapplicantIncome"]
    data["LoanAmountToIncome"] = data["LoanAmount"] / data["TotalIncome"].where(data["TotalIncome"] != 0)
    data["LoanTermYears"] = data["Loan_Amount_Term"] / 12.0

    return data
