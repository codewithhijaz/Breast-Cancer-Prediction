
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

# Load the trained model bundle
bundle = joblib.load(Path(__file__).resolve().parent / "data.pkl")

model = bundle["model"]
feature_names = bundle["feature_names"]

st.set_page_config(page_title="Breast Cancer Prediction", page_icon="🔬")

st.title("Breast Cancer Prediction")
st.write("Educational machine learning demonstration")

st.warning(
    "This application is for educational purposes only. "
    "It must not be used to diagnose or make medical decisions."
)

st.subheader("Enter feature values")

with st.form("prediction_form"):
    values = {}

    for feature in feature_names:
        if feature.startswith("Unnamed:"):
            continue

        values[feature] = st.number_input(
            feature,
            value=0.0,
            format="%.6f"
        )

    submitted = st.form_submit_button("Predict")

if submitted:
    input_data = pd.DataFrame([values], columns=feature_names)
    prediction = model.predict(input_data)

    st.subheader("Model Prediction")
    st.write(f"Predicted class: {prediction[0]}")
    st.caption(
        "This is a model output, not a medical diagnosis."
    )
