import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt


# =========================
# LOAD MODEL
# =========================

model = joblib.load('models/best_model.pkl')
scaler = joblib.load('models/preprocessor.pkl')
feature_cols = joblib.load('models/feature_columns.pkl')


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(page_title='Diabetes AI Predictor')

st.title('Explainable AI-Driven Diabetes Prediction System')

st.write('Enter patient details below.')


# =========================
# INPUTS
# =========================

pregnancies = st.number_input('Pregnancies', 0, 20, 1)
glucose = st.number_input('Glucose', 0, 300, 120)
blood_pressure = st.number_input('Blood Pressure', 0, 200, 70)
skin = st.number_input('Skin Thickness', 0, 100, 20)
insulin = st.number_input('Insulin', 0, 900, 80)
bmi = st.number_input('BMI', 0.0, 70.0, 25.0)
pedigree = st.number_input('Diabetes Pedigree Function', 0.0, 3.0, 0.5)
age = st.number_input('Age', 1, 120, 30)


# =========================
# FEATURE ENGINEERING
# =========================

glucose_bmi_ratio = glucose / bmi if bmi != 0 else 0
age_preg_ratio = age / (pregnancies + 1)

risk_score = (
    0.4 * glucose +
    0.3 * bmi +
    0.2 * age +
    0.1 * blood_pressure
)


# =========================
# CREATE INPUT DATAFRAME
# =========================

input_df = pd.DataFrame([
    [
        pregnancies,
        glucose,
        blood_pressure,
        skin,
        insulin,
        bmi,
        pedigree,
        age,
        glucose_bmi_ratio,
        age_preg_ratio,
        risk_score
    ]
], columns=feature_cols)


# =========================
# PREDICT
# =========================

if st.button('Predict'):

    scaled_data = scaler.transform(input_df)

    prediction = model.predict(scaled_data)[0]

    probability = model.predict_proba(scaled_data)[0][1]

    st.subheader('Prediction Result')

    if prediction == 1:
        st.error(f'High Risk of Diabetes ({probability:.2%})')
    else:
        st.success(f'Low Risk of Diabetes ({probability:.2%})')


    # =========================
    # RISK CATEGORY
    # =========================

    if probability < 0.3:
        st.info('Risk Category: LOW')
    elif probability < 0.7:
        st.warning('Risk Category: MODERATE')
    else:
        st.error('Risk Category: HIGH')


    # =========================
    # SHAP EXPLANATION
    # =========================

    explainer = shap.Explainer(model.predict, scaled_data)

    shap_values = explainer(scaled_data)

    st.subheader('SHAP Explainability')

    fig, ax = plt.subplots()

    shap.plots.waterfall(shap_values[0], show=False)

    st.pyplot(fig)