"""Streamlit interface for the Loan Approval Prediction project."""
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

from src.features import prepare_features, RAW_FEATURES

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

MODEL_PATH = Path("artifacts/loan_approval_model.joblib")
METRICS_PATH = Path("artifacts/metrics.json")
COMPARISON_PATH = Path("artifacts/model_comparison.csv")
DATA_PATH = Path("data/train_u6lujuX_CVtuZ9i.csv")
FIGURE_DIR = Path("reports/figures")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def show_home():
    st.title("🏦 Intelligent Loan Approval Prediction")
    st.write(
        "A machine-learning demonstration that estimates loan application "
        "outcomes from applicant and loan attributes."
    )
    st.info(
        "Educational use only. This prototype is not a bank decision system, "
        "does not establish creditworthiness, and must not be used to approve "
        "or reject real applicants."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction type", "Classification")
    c2.metric("Model family", "Ensemble / ML")
    c3.metric("Interface", "Streamlit")
    st.subheader("Project workflow")
    st.markdown(
        "1. Enter applicant information\n"
        "2. Apply the saved preprocessing and prediction pipeline\n"
        "3. Review the model's estimated class probability\n"
        "4. Explore offline model evaluation results"
    )


def show_prediction(model):
    st.title("Loan Application Prediction")
    st.caption("Enter illustrative applicant details below.")
    with st.form("prediction_form"):
        left, right = st.columns(2)
        with left:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self-employed", ["No", "Yes"])
            property_area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
        with right:
            applicant_income = st.number_input("Applicant monthly income", min_value=0, value=5000, step=500)
            coapplicant_income = st.number_input("Co-applicant monthly income", min_value=0, value=0, step=500)
            loan_amount = st.number_input("Loan amount (dataset units)", min_value=1, value=150, step=10)
            loan_term = st.selectbox("Loan term (months)", [360, 300, 240, 180, 120, 60])
            credit_history = st.selectbox(
                "Credit history indicator",
                options=[1.0, 0.0],
                format_func=lambda x: "Meets dataset positive-history coding (1)" if x == 1.0
                else "Does not meet dataset positive-history coding (0)"
            )
        submitted = st.form_submit_button("Predict loan outcome", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Property_Area": property_area
        }])
        features = prepare_features(row)
        prediction = int(model.predict(features)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(features)[0][1])

        st.subheader("Model output")
        if prediction == 1:
            st.success("Predicted class: Loan Approved (Y)")
        else:
            st.warning("Predicted class: Loan Rejected (N)")
        if probability is not None:
            st.metric("Estimated probability of the Approved class", f"{probability:.1%}")
            st.caption(
                "This is a model probability estimate, not the probability that a "
                "bank will approve the application. It may be poorly calibrated."
            )
        st.write("Submitted applicant information")
        st.dataframe(row, use_container_width=True)


def show_performance():
    st.title("Model Performance")
    if not METRICS_PATH.exists() or not COMPARISON_PATH.exists():
        st.warning("Training artifacts are missing. Run `python -m src.train` first.")
        return

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    comparison = pd.read_csv(COMPARISON_PATH)

    a, b, c, d, e = st.columns(5)
    a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    b.metric("Precision", f"{metrics['precision']:.3f}")
    c.metric("Recall", f"{metrics['recall']:.3f}")
    d.metric("F1-score", f"{metrics['f1']:.3f}")
    e.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    st.subheader("Cross-validation model comparison")
    st.dataframe(comparison, use_container_width=True)
    st.bar_chart(comparison.set_index("Model")[["CV Accuracy", "CV F1", "CV ROC-AUC"]])

    st.subheader("Best hyperparameters")
    st.json(metrics["best_parameters"])

    for filename, title in [
        ("confusion_matrix.png", "Confusion matrix"),
        ("roc_curve.png", "ROC curve")
    ]:
        path = FIGURE_DIR / filename
        if path.exists():
            st.subheader(title)
            st.image(str(path), use_container_width=True)

    report_path = Path("reports/classification_report.txt")
    if report_path.exists():
        with st.expander("Classification report"):
            st.code(report_path.read_text(encoding="utf-8"))


def show_dataset():
    st.title("Dataset Explorer")
    if not DATA_PATH.exists():
        st.info("Place the training CSV in the data folder to enable this page.")
        return
    data = pd.read_csv(DATA_PATH)
    st.write("Dataset shape:", data.shape)
    st.dataframe(data.head(20), use_container_width=True)
    st.subheader("Missing values")
    missing = data.isna().sum().rename("Missing values").to_frame()
    st.dataframe(missing, use_container_width=True)
    if "Loan_Status" in data.columns:
        st.subheader("Loan status distribution")
        st.bar_chart(data["Loan_Status"].value_counts())


model = load_model()
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Predict Loan", "Model Performance", "Dataset Explorer"]
)

if page == "Home":
    show_home()
elif page == "Predict Loan":
    if model is None:
        st.error("Trained model not found. Follow the README training steps first.")
    else:
        show_prediction(model)
elif page == "Model Performance":
    show_performance()
else:
    show_dataset()

st.sidebar.markdown("---")
st.sidebar.caption("Academic ML prototype • Not for real lending decisions")
