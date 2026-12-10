"""Streamlit app for House Price Prediction.
Run locally:  streamlit run app.py
"""

import os
import joblib
import pandas as pd
import streamlit as st
from train_model import train, FEATURES, MODEL_FILE

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):   # train automatically on first run
        return train()
    return joblib.load(MODEL_FILE)


model = load_model()

st.title("🏠 House Price Prediction")
st.write("Enter the property details and get an estimated price (Linear Regression model).")

col1, col2 = st.columns(2)
with col1:
    area = st.number_input("Area (sq ft)", 300, 6000, 1200, step=50)
    bedrooms = st.slider("Bedrooms", 1, 6, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)
with col2:
    age = st.slider("Age of property (years)", 0, 50, 5)
    distance = st.slider("Distance from city centre (km)", 1.0, 40.0, 8.0)
    parking = st.selectbox("Parking spaces", [0, 1, 2, 3], index=1)

if st.button("Predict price", type="primary"):
    row = pd.DataFrame([[area, bedrooms, bathrooms, age, distance, parking]], columns=FEATURES)
    price = float(model.predict(row)[0])
    if price <= 0:
        st.warning("These inputs are outside the range the model learned from. Try more typical values.")
    else:
        st.success(f"Estimated price: ₹{price:,.2f} lakhs  (≈ ₹{price / 100:,.2f} crore)")

with st.expander("How does the model decide?"):
    coefs = pd.DataFrame({"Feature": FEATURES, "Impact on price (lakhs)": model.coef_.round(3)})
    st.dataframe(coefs, hide_index=True)
    st.caption("Positive = raises the price, negative = lowers it. Trained on sample data.")
