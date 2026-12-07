
import streamlit as st
import pandas as pd
import joblib

# Load saved model and scaler
model = joblib.load("student_model.pkl")
scaler = joblib.load("student_scaler.pkl")

# Page configuration
st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide"
)

# Application heading
st.title("🎓 Student Performance Prediction")
st.caption("Machine Learning powered academic performance analysis")

st.divider()

# Sidebar
st.sidebar.header("About Project")
st.sidebar.write(
    "This application uses Logistic Regression "
    "to predict student academic performance."
)

st.sidebar.info("Model: Logistic Regression")

# Main layout
left, right = st.columns(2)

with left:
    st.subheader("Student Information")

    attendance = st.slider(
        "Attendance (%)", 0, 100, 75
    )

    study_hours = st.slider(
        "Study Hours Per Day", 0, 12, 4
    )

    previous_marks = st.slider(
        "Previous Marks", 0, 100, 60
    )

    predict_button = st.button(
        "Predict Performance",
        type="primary",
        use_container_width=True
    )

with right:
    st.subheader("Student Details")

    st.metric("Attendance", f"{attendance}%")
    st.metric("Daily Study", f"{study_hours} Hours")
    st.metric("Previous Marks", f"{previous_marks}/100")

# Prediction
if predict_button:

    student = pd.DataFrame(
        [[attendance, study_hours, previous_marks]],
        columns=[
            "Attendance",
            "Study_Hours",
            "Previous_Marks"
        ]
    )

    scaled_student = scaler.transform(student)

    prediction = model.predict(scaled_student)[0]

    probability = model.predict_proba(
        scaled_student
    )[0][1]

    st.divider()
    st.subheader("Prediction Results")

    if prediction == 1:
        st.success("Predicted Result: PASS")
    else:
        st.error("Predicted Result: FAIL")

    st.write("Probability of passing")

    st.progress(float(probability))

    st.metric(
        "Pass Probability",
        f"{probability * 100:.2f}%"
    )

    # Download report
    report = pd.DataFrame({
        "Attendance": [attendance],
        "Study_Hours": [study_hours],
        "Previous_Marks": [previous_marks],
        "Predicted_Result": [
            "Pass" if prediction == 1 else "Fail"
        ],
        "Pass_Probability": [
            round(probability * 100, 2)
        ]
    })

    csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Prediction Report",
        data=csv,
        file_name="student_prediction.csv",
        mime="text/csv"
    )
