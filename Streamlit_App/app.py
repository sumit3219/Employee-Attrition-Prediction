import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👨‍💼",
    layout="wide"
)

# -------------------------------
# Locate Model Folder
# -------------------------------

CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

MODEL_DIR = os.path.join(PROJECT_ROOT, "Model")

# -------------------------------
# Load Saved Files
# -------------------------------

model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))

scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

encoders = joblib.load(
    os.path.join(MODEL_DIR, "label_encoders.pkl")
)

feature_names = joblib.load(
    os.path.join(MODEL_DIR, "feature_names.pkl")
)

category_options = joblib.load(
    os.path.join(MODEL_DIR, "category_options.pkl")
)

default_values = joblib.load(
    os.path.join(MODEL_DIR, "default_values.pkl")
)

# -------------------------------
# Helper Functions
# -------------------------------

def encode_feature(column, value):
    """
    Encode categorical value
    """

    if column not in encoders:
        return value

    encoder = encoders[column]

    return encoder.transform([value])[0]


def build_input_dictionary():

    data = default_values.copy()

    return data


# -------------------------------
# Title
# -------------------------------

st.title("👨‍💼 Employee Attrition Prediction System")

st.caption(
    "Predict whether an employee is likely to leave the organization using Machine Learning."
)

st.divider()

# -------------------------------
# Sidebar
# -------------------------------

with st.sidebar:

    st.header("Project Details")

    st.write("Employee Attrition Prediction")

    st.write("AIML Summer Internship")

    st.write("MNNIT Allahabad")

    st.divider()

    st.markdown("### Workflow")

    st.success("✔ Data Cleaning")

    st.success("✔ Feature Engineering")

    st.success("✔ Data Balancing")

    st.success("✔ Model Training")

    st.success("✔ Deployment")

    st.divider()

    st.info(
        "This application predicts whether an employee is likely to leave based on important workplace factors."
    )

# -------------------------------
# Input Form
# -------------------------------

st.header("Employee Details")

col1, col2 = st.columns(2)

# =====================================================
# Employee Details
# =====================================================

left, right = st.columns(2)

with left:

    st.subheader("👤 Personal Details")

    age = st.slider("Age", 18, 60, 30)

    gender = st.selectbox(
        "Gender",
        category_options["Gender"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        category_options["MaritalStatus"]
    )

    education = st.slider(
        "Education Level",
        1,
        5,
        3
    )

    education_field = st.selectbox(
        "Education Field",
        category_options["EducationField"]
    )

    distance = st.slider(
        "Distance From Home",
        1,
        30,
        5
    )

    business_travel = st.selectbox(
        "Business Travel",
        category_options["BusinessTravel"]
    )

with right:

    st.subheader("💼 Job Details")

    department = st.selectbox(
        "Department",
        category_options["Department"]
    )

    job_role = st.selectbox(
        "Job Role",
        category_options["JobRole"]
    )

    monthly_income = st.number_input(
        "Monthly Income",
        1000,
        50000,
        5000,
        step=500
    )

    overtime = st.selectbox(
        "OverTime",
        category_options["OverTime"]
    )

    total_working_years = st.slider(
        "Total Working Years",
        0,
        40,
        10
    )

    years_at_company = st.slider(
        "Years At Company",
        0,
        40,
        5
    )

st.divider()

left, right = st.columns(2)

with left:

    st.subheader("📈 Performance")

    job_satisfaction = st.slider(
        "Job Satisfaction",
        1,
        4,
        3
    )

    environment_satisfaction = st.slider(
        "Environment Satisfaction",
        1,
        4,
        3
    )

    relationship_satisfaction = st.slider(
        "Relationship Satisfaction",
        1,
        4,
        3
    )

with right:

    st.subheader("⚙ Workplace")

    work_life_balance = st.slider(
        "Work Life Balance",
        1,
        4,
        3
    )

    stock_option_level = st.slider(
        "Stock Option Level",
        0,
        3,
        1
    )

    years_in_current_role = st.slider(
        "Years In Current Role",
        0,
        20,
        3
    )

predict = st.button(
    "🔍 Predict Attrition",
    use_container_width=True
)

# =====================================================
# Prediction
# =====================================================

if predict:

    # Start with default values
    employee = default_values.copy()

    # ----------------------------
    # User Inputs
    # ----------------------------

    employee["Age"] = age
    employee["Gender"] = gender
    employee["MaritalStatus"] = marital_status
    employee["Education"] = education
    employee["EducationField"] = education_field
    employee["BusinessTravel"] = business_travel

    employee["Department"] = department
    employee["JobRole"] = job_role
    employee["MonthlyIncome"] = monthly_income
    employee["OverTime"] = overtime

    employee["DistanceFromHome"] = distance

    employee["JobSatisfaction"] = job_satisfaction
    employee["EnvironmentSatisfaction"] = environment_satisfaction
    employee["RelationshipSatisfaction"] = relationship_satisfaction

    employee["WorkLifeBalance"] = work_life_balance

    employee["TotalWorkingYears"] = total_working_years
    employee["YearsAtCompany"] = years_at_company
    employee["YearsInCurrentRole"] = years_in_current_role

    employee["StockOptionLevel"] = stock_option_level

    # ----------------------------
    # Create DataFrame
    # ----------------------------

    input_df = pd.DataFrame([employee])

    # Encode only categorical columns
    for column in input_df.columns:

        if column in encoders:

            input_df[column] = encoders[column].transform(
                input_df[column]
            )

    # Keep only required features
    input_df = input_df[feature_names]

    # Scale
    input_scaled = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_scaled)[0]
        confidence = float(np.max(probability) * 100)
    else:
        probability = None
        confidence = None

    st.divider()

    st.header("Prediction Result")

    if prediction == 0:

        st.success("✅ Employee is likely to stay in the company.")

    else:

        st.error("⚠️ Employee is likely to leave the company.")

    if confidence is not None:

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

    st.divider()

    st.subheader("Input Summary")

    summary = pd.DataFrame({

        "Feature": [
            "Age",
            "Department",
            "Job Role",
            "Monthly Income",
            "Business Travel",
            "OverTime",
            "Job Satisfaction",
            "Years At Company"
        ],

        "Value": [

            age,

            department,

            job_role,

            monthly_income,

            business_travel,

            overtime,

            job_satisfaction,

            years_at_company

        ]

    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    if probability is not None:

        chart = pd.DataFrame({

            "Status": ["Stay", "Leave"],

            "Probability": probability * 100

        })

        st.bar_chart(
            chart.set_index("Status")
        )
    
# =====================================================
# Footer
# =====================================================

st.divider()

col1, col2 = st.columns(2)

with col1:

    st.caption("Employee Attrition Prediction System")

with col2:

    st.caption("Developed for AIML Summer Internship, MNNIT Allahabad")

st.markdown(
    """
    <style>

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)
