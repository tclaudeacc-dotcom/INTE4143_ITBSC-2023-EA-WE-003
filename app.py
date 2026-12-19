# ==========================================
# STUDENT EARLY WARNING SYSTEM
# Streamlit Web Application
# ==========================================

import streamlit as st
import pandas as pd
import joblib

# ------------------------------------------
# 1. PAGE CONFIGURATION
# Technical Term: Page Configuration
# ------------------------------------------

st.set_page_config(
    page_title="Student Early Warning System",
    page_icon="🎓",
    layout="centered"
)

# ------------------------------------------
# 2. LOAD TRAINED MACHINE LEARNING MODEL
# Technical Term: Model Loading & Resource Caching
# ------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


model = load_model()

# ------------------------------------------
# 3. APPLICATION TITLE
# Technical Term: User Interface Development
# ------------------------------------------

st.title("🎓 Student Early Warning System")

st.write(
    "Enter the student's academic and personal details "
    "to predict the probability of passing the final examination."
)

st.divider()

# ------------------------------------------
# 4. STUDENT INPUT WIDGETS
# Technical Term: Feature Input Collection
# ------------------------------------------

st.subheader("Student Information")

col1, col2 = st.columns(2)

with col1:

    attendance_pct = st.number_input(
        "Attendance Percentage",
        min_value=0.0,
        max_value=100.0,
        value=78.3,
        step=0.1
    )

    study_hours_week = st.number_input(
        "Study Hours per Week",
        min_value=0.0,
        max_value=100.0,
        value=9.2,
        step=0.1
    )

    assignment_avg = st.number_input(
        "Assignment Average",
        min_value=0.0,
        max_value=100.0,
        value=62.95,
        step=0.1
    )

    mid_exam_mark = st.number_input(
        "Mid Exam Mark",
        min_value=0,
        max_value=100,
        value=55
    )

    lab_hours_week = st.number_input(
        "Lab Hours per Week",
        min_value=0.0,
        max_value=100.0,
        value=6.0,
        step=0.1
    )

with col2:

    part_time_job = st.selectbox(
        "Part-Time Job",
        options=["No", "Yes"]
    )

    internet_access = st.selectbox(
        "Internet Access",
        options=["No", "Yes"]
    )

    distance_km = st.number_input(
        "Distance from University (km)",
        min_value=0.0,
        max_value=200.0,
        value=13.1,
        step=0.1
    )

    al_stream = st.selectbox(
        "A/L Stream",
        options=[
            "Arts",
            "Biological Science",
            "Commerce",
            "Physical Science",
            "Technology"
        ]
    )

    sleep_hours = st.number_input(
        "Sleep Hours per Day",
        min_value=0.0,
        max_value=24.0,
        value=6.8,
        step=0.1
    )

# ------------------------------------------
# 5. PREDICTION BUTTON
# Technical Term: Event Handling
# ------------------------------------------

st.divider()

if st.button("🔍 Predict Result", type="primary", use_container_width=True):

    # --------------------------------------
    # 6. CREATE ONE-ROW DATAFRAME
    # Technical Term: DataFrame Construction
    # --------------------------------------

    student_data = pd.DataFrame([{
        "attendance_pct": attendance_pct,
        "study_hours_week": study_hours_week,
        "assignment_avg": assignment_avg,
        "mid_exam_mark": mid_exam_mark,
        "lab_hours_week": lab_hours_week,
        "part_time_job": part_time_job,
        "internet_access": internet_access,
        "distance_km": distance_km,
        "al_stream": al_stream,
        "sleep_hours": sleep_hours
    }])

    # --------------------------------------
    # 7. MODEL PREDICTION
    # Technical Term: Model Inference
    # --------------------------------------

    prediction = model.predict(student_data)

    # --------------------------------------
    # 8. PASS PROBABILITY
    # Technical Term: Probability Estimation
    # --------------------------------------

    probabilities = model.predict_proba(student_data)

    pass_probability = probabilities[
        0, list(model.classes_).index(1)
    ]

    # --------------------------------------
    # 9. DISPLAY PREDICTION
    # Technical Term: Prediction Presentation
    # --------------------------------------

    st.subheader("Prediction Result")

    if prediction[0] == 1:

        st.success("Predicted Result: PASS")

    else:

        st.error("Predicted Result: FAIL")

    st.metric(
        label="Probability of Passing",
        value=f"{pass_probability * 100:.2f}%"
    )

    st.progress(float(pass_probability))

    st.write("### Student Data Used for Prediction")

    st.dataframe(
        student_data,
        use_container_width=True
    )

    st.caption(
        "This prediction is an estimate generated by the "
        "machine learning model, not a guaranteed examination result."
    )

# ------------------------------------------
# END OF APPLICATION
# ------------------------------------------