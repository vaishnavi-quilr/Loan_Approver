import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Loan Approval Classifier",
    page_icon="🏦",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.stop()

st.title("Loan Approval Classifier")
st.write("Enter an applicant's financial details to receive a model prediction.")

st.info(
    "This is an educational machine-learning prototype. "
    "Its predictions are not actual lending decisions."
)

with st.form("applicant_form"):

    st.subheader("Personal and Employment Details")

    col1, col2 = st.columns(2)

    with col1:
        dependents = st.number_input(
            "Number of dependents",
            min_value=0,
            max_value=20,
            value=2
        )

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

    with col2:
        self_employed = st.selectbox(
            "Self-employed",
            ["No", "Yes"]
        )

    st.subheader("Loan Details")

    col1, col2 = st.columns(2)

    with col1:
        income_annum = st.number_input(
            "Annual income (₹)",
            min_value=200000,
            max_value=9900000,
            value=8000000,
            step=100000
        )

        loan_amount = st.number_input(
            "Loan amount (₹)",
            min_value=300000,
            max_value=39500000,
            value=15000000,
            step=100000
        )

    with col2:
        loan_term = st.number_input(
            "Loan term (years)",
            min_value=2,
            max_value=20,
            value=10
        )

        cibil_score = st.number_input(
            "CIBIL score",
            min_value=300,
            max_value=900,
            value=780
        )

    st.subheader("Applicant Assets")

    residential_assets_value = st.number_input(
        "Residential assets value (₹)",
        min_value=0,
        max_value=40000000,
        value=5000000,
        step=100000
    )

    commercial_assets_value = st.number_input(
        "Commercial assets value (₹)",
        min_value=0,
        max_value=40000000,
        value=2000000,
        step=100000
    )

    luxury_assets_value = st.number_input(
        "Luxury assets value (₹)",
        min_value=0,
        max_value=40000000,
        value=3000000,
        step=100000
    )

    bank_asset_value = st.number_input(
        "Bank assets value (₹)",
        min_value=0,
        max_value=40000000,
        value=1000000,
        step=100000
    )

    submitted = st.form_submit_button(
        "Review Application",
        use_container_width=True
    )

if submitted:

    applicant = pd.DataFrame([{
        "no_of_dependents": dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value
    }])

    try:
        prediction = int(model.predict(applicant)[0])
        probabilities = model.predict_proba(applicant)[0]

        class_probabilities = dict(
            zip(model.classes_, probabilities)
        )

        approved_probability = class_probabilities.get(1, 0) * 100
        rejected_probability = class_probabilities.get(0, 0) * 100

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Predicted Result: APPROVED")
        else:
            st.error("Predicted Result: REJECTED")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Estimated approval probability",
                f"{approved_probability:.2f}%"
            )

        with col2:
            st.metric(
                "Estimated rejection probability",
                f"{rejected_probability:.2f}%"
            )

        st.caption(
            "These are model-estimated probabilities, not guaranteed "
            "outcomes or calibrated lending-risk assessments."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")