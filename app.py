import streamlit as st
import joblib
import pandas as pd
import time

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Load Model
model = joblib.load("house_price_model.pkl")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("🏠 House Price Prediction")

st.sidebar.info("""
### About Project

This project predicts house prices using Machine Learning.

### Algorithm
- Linear Regression
- Random Forest

### Dataset
House Prices - Advanced Regression Techniques

### Developer
Komal Prajapati
""")

# -----------------------------
# Main Title
# -----------------------------
st.title("🏠 AI House Price Prediction")

st.write("Predict House Prices using Machine Learning")

st.divider()

# -----------------------------
# Metrics
# -----------------------------
col1, col2, col3 = st.columns(3)

col1.metric("Model", "Random Forest")
col2.metric("Dataset", "1460 Houses")
col3.metric("Features", "80+")

st.divider()

# -----------------------------
# Input Section
# -----------------------------
left, right = st.columns(2)

with left:

    overall_qual = st.slider(
        "Overall Quality",
        1,
        10,
        5
    )

    gr_liv_area = st.number_input(
        "Living Area (sq ft)",
        min_value=500,
        max_value=6000,
        value=1500
    )

    garage_cars = st.slider(
        "Garage Cars",
        0,
        5,
        2
    )

with right:

    total_bsmt_sf = st.number_input(
        "Basement Area",
        min_value=0,
        max_value=3000,
        value=900
    )

    year_built = st.number_input(
        "Year Built",
        min_value=1900,
        max_value=2025,
        value=2005
    )

st.divider()

# -----------------------------
## -----------------------------
# Prediction Button
# -----------------------------
if st.button("🚀 Predict House Price"):

    with st.spinner("Predicting House Price..."):
        time.sleep(2)

    # Create Input DataFrame
    input_data = pd.DataFrame({
        "OverallQual": [overall_qual],
        "GrLivArea": [gr_liv_area],
        "GarageCars": [garage_cars],
        "TotalBsmtSF": [total_bsmt_sf],
        "YearBuilt": [year_built]
    })

    # Predict Price
    prediction = model.predict(input_data)

    # Show Success
    st.success("Prediction Completed Successfully! ✅")

    # Show Price
    st.metric(
        label="🏠 Estimated House Price",
        value=f"₹ {prediction[0]:,.0f}"
    )

    st.divider()

    st.subheader("📋 House Details")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Overall Quality:**", overall_qual)
        st.write("**Living Area:**", gr_liv_area, "sq ft")
        st.write("**Garage Capacity:**", garage_cars)

    with col2:
        st.write("**Basement Area:**", total_bsmt_sf, "sq ft")
        st.write("**Year Built:**", year_built)

    st.balloons()