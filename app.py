import streamlit as st
import pandas as pd
import joblib

# load the saved model
model = joblib.load('rf_burnout_model.pkl')

# page title
st.set_page_config(page_title="Student Mental Health Detector", page_icon="🧠")

st.title("🧠 Student Mental Health Risk Detector")
st.write("This app uses machine learning to predict your mental health risk level based on your academic and lifestyle information.")
st.write("---")

# input form
st.subheader("Please fill in your details:")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 17, 30, 20)
    gender = st.selectbox("Gender", ["Male", "Female"])
    academic_year = st.selectbox("Academic Year", [1, 2, 3, 4])
    study_hours_per_day = st.slider("Study Hours Per Day", 1, 14, 5)
    exam_pressure = st.slider("Exam Pressure (1-10)", 1, 10, 5)
    academic_performance = st.slider("Academic Performance (1-10)", 1, 10, 7)
    stress_level = st.slider("Stress Level (1-10)", 1, 10, 5)
    anxiety_score = st.slider("Anxiety Score (1-10)", 1, 10, 5)
    depression_score = st.slider("Depression Score (1-10)", 1, 10, 3)

with col2:
    sleep_hours = st.slider("Sleep Hours Per Night", 3, 10, 7)
    physical_activity = st.slider("Physical Activity (hrs/week)", 0, 14, 3)
    social_support = st.slider("Social Support (1-10)", 1, 10, 6)
    screen_time = st.slider("Screen Time (hrs/day)", 1, 12, 5)
    internet_usage = st.slider("Internet Usage (hrs/day)", 1, 12, 4)
    financial_stress = st.slider("Financial Stress (1-10)", 1, 10, 4)
    family_expectation = st.slider("Family Expectation (1-10)", 1, 10, 6)
    burnout_score = st.slider("Burnout Score (1-10)", 1, 10, 4)
    mental_health_index = st.slider("Mental Health Index (1-10)", 1, 10, 6)
    dropout_risk = st.selectbox("Dropout Risk", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

st.write("---")

# predict button
if st.button("🔍 Predict My Risk Level", use_container_width=True):

    # encode gender
    gender_encoded = 1 if gender == "Male" else 0

    # prepare input data - must match training column order exactly
    input_data = pd.DataFrame([[
        age, gender_encoded, academic_year,
        study_hours_per_day, exam_pressure, academic_performance,
        stress_level, anxiety_score, depression_score, sleep_hours,
        physical_activity, social_support, screen_time, internet_usage,
        financial_stress, family_expectation, burnout_score,
        mental_health_index, dropout_risk
    ]], columns=[
        'age', 'gender', 'academic_year', 'study_hours_per_day',
        'exam_pressure', 'academic_performance', 'stress_level',
        'anxiety_score', 'depression_score', 'sleep_hours',
        'physical_activity', 'social_support', 'screen_time',
        'internet_usage', 'financial_stress', 'family_expectation',
        'burnout_score', 'mental_health_index', 'dropout_risk'
    ])

    # make prediction
    result = model.predict(input_data)[0]

    # show result with color
    if result == 0:
        st.success(f"✅ Predicted Risk Level: **Low Risk**\nYour mental health indicators look healthy. Keep maintaining your good habits!")
    elif result == 1:
        st.warning(f"⚠️ Predicted Risk Level: **Medium Risk**\nSome indicators suggest moderate stress. Consider talking to a counselor or taking breaks.")
    else:
        st.error(f"🚨 Predicted Risk Level: **High Risk**\nYour indicators suggest high burnout risk. Please seek support from your university's counseling center.")

st.write("---")
st.caption("BCI3333 Machine Learning Applications | CD23045 Rabiatul Adawiah")
