from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


# =========================================================
# Cấu hình
# =========================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "final_churn_model.joblib"
)

MODEL_INFO_PATH = (
    BASE_DIR / "models" / "final_model_info.json"
)


# =========================================================
# Tải mô hình
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình: {MODEL_PATH}"
        )

    if not MODEL_INFO_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy metadata: {MODEL_INFO_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(
        MODEL_INFO_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        model_info = json.load(file)

    return model, model_info


try:
    model, model_info = load_model()

except Exception as error:
    st.error(f"Không thể tải mô hình: {error}")
    st.stop()


THRESHOLD = float(
    model_info.get("threshold", 0.35)
)


# =========================================================
# Hàm hỗ trợ
# =========================================================

def yes_no_input(label: str, key: str) -> str:
    return st.selectbox(
        label,
        ["No", "Yes"],
        key=key
    )


def internet_service_input(
    label: str,
    key: str
) -> str:
    return st.selectbox(
        label,
        [
            "No",
            "Yes",
            "No internet service"
        ],
        key=key
    )


def get_risk_level(probability: float) -> str:
    if probability >= 0.75:
        return "Very High"

    if probability >= 0.50:
        return "High"

    if probability >= THRESHOLD:
        return "Moderate"

    return "Low"


def get_recommendations(
    customer: dict,
    probability: float
) -> list[str]:
    recommendations = []

    if customer["contract"] == "Month-to-month":
        recommendations.append(
            "Offer an incentive for a longer-term contract."
        )

    if customer["tenure_months"] <= 6:
        recommendations.append(
            "Provide onboarding and early-service support."
        )

    if customer["monthly_charges"] >= 80:
        recommendations.append(
            "Review the customer's package and monthly charges."
        )

    if customer["tech_support"] == "No":
        recommendations.append(
            "Offer a technical-support trial or service review."
        )

    if customer["online_security"] == "No":
        recommendations.append(
            "Offer an online-security trial or service bundle."
        )

    if customer["payment_method"] == "Electronic check":
        recommendations.append(
            "Promote automatic or more convenient payment options."
        )

    if probability < THRESHOLD:
        recommendations.append(
            "Continue standard customer monitoring."
        )

    if not recommendations:
        recommendations.append(
            "Contact the customer to identify service concerns."
        )

    return recommendations


# =========================================================
# Giao diện
# =========================================================

st.title("Customer Churn Prediction")

st.write(
    "Enter customer information to estimate churn risk "
    "using the final Tuned XGBoost model."
)

st.caption(
    f"Classification threshold: {THRESHOLD:.2f}"
)


with st.form("customer_form"):
    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            ["No","Yes"],
        )

        partner = yes_no_input(
            "Partner",
            "partner"
        )

        dependents = yes_no_input(
            "Dependents",
            "dependents"
        )

        tenure_months = st.number_input(
            "Tenure Months",
            min_value=0,
            max_value=72,
            value=12,
            step=1
        )

        phone_service = yes_no_input(
            "Phone Service",
            "phone_service"
        )

    with col2:
        multiple_lines = st.selectbox(
            "Multiple Lines",
            [
                "No",
                "Yes",
                "No phone service"
            ]
        )

        internet_service = st.selectbox(
            "Internet Service",
            [
                "DSL",
                "Fiber optic",
                "No"
            ]
        )

        online_security = internet_service_input(
            "Online Security",
            "online_security"
        )

        online_backup = internet_service_input(
            "Online Backup",
            "online_backup"
        )

        device_protection = internet_service_input(
            "Device Protection",
            "device_protection"
        )

        tech_support = internet_service_input(
            "Tech Support",
            "tech_support"
        )

    with col3:
        streaming_tv = internet_service_input(
            "Streaming TV",
            "streaming_tv"
        )

        streaming_movies = internet_service_input(
            "Streaming Movies",
            "streaming_movies"
        )

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        paperless_billing = yes_no_input(
            "Paperless Billing",
            "paperless_billing"
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=0.1
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=float(
                monthly_charges * tenure_months
            ),
            step=1.0
        )

    submitted = st.form_submit_button(
        "Predict Churn Risk",
        use_container_width=True
    )


# =========================================================
# Dự đoán
# =========================================================

if submitted:
    customer_data = {
        "gender": gender,
        "senior_citizen": senior_citizen,
        "partner": partner,
        "dependents": dependents,
        "tenure_months": tenure_months,
        "phone_service": phone_service,
        "multiple_lines": multiple_lines,
        "internet_service": internet_service,
        "online_security": online_security,
        "online_backup": online_backup,
        "device_protection": device_protection,
        "tech_support": tech_support,
        "streaming_tv": streaming_tv,
        "streaming_movies": streaming_movies,
        "contract": contract,
        "paperless_billing": paperless_billing,
        "payment_method": payment_method,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges
    }

    customer_df = pd.DataFrame(
        [customer_data]
    )

    churn_probability = float(
        model.predict_proba(
            customer_df
        )[0, 1]
    )

    predicted_churn = int(
        churn_probability >= THRESHOLD
    )

    risk_level = get_risk_level(
        churn_probability
    )

    st.divider()
    st.subheader("Prediction Result")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Churn Probability",
        f"{churn_probability * 100:.2f}%"
    )

    metric2.metric(
        "Risk Level",
        risk_level
    )

    metric3.metric(
        "Prediction",
        (
            "Likely to Churn"
            if predicted_churn == 1
            else "Not Likely to Churn"
        )
    )

    st.progress(
        min(
            max(churn_probability, 0.0),
            1.0
        ),
        text=(
            f"Estimated churn risk: "
            f"{churn_probability * 100:.2f}%"
        )
    )

    if predicted_churn == 1:
        st.warning(
            "This customer is classified as being at "
            "risk of churn."
        )
    else:
        st.success(
            "This customer is currently classified as "
            "lower risk."
        )

    st.subheader("Suggested Retention Actions")

    recommendations = get_recommendations(
        customer_data,
        churn_probability
    )

    for recommendation in recommendations:
        st.write(f"- {recommendation}")

    with st.expander("View model input"):
        st.dataframe(
            customer_df.T.rename(
                columns={0: "Value"}
            ),
            use_container_width=True
        )