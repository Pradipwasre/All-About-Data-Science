import streamlit as st
import pandas as pd

st.title("Streamlit Widgets")

# ---- Basic widgets ----
st.write("Hello, this is st.write")
name = st.text_input("Name")
age = st.slider("Age", 0, 100, 25)
city = st.selectbox("City", ["Pune", "Mumbai", "Delhi"])
skills = st.multiselect("Skills", ["Python", "SQL", "GenAI"])
level = st.radio("Level", ["Beginner", "Advanced"])
agree = st.checkbox("I agree")

if st.button("Submit"):
    st.success(f"{name}, {age}, {city}, {skills}, {level}, {agree}")

# ---- ML project widgets ----
st.header("ML Project Widgets")

# Sidebar: put model settings here
model = st.sidebar.selectbox("Model", ["Linear Regression", "Random Forest", "XGBoost"])
test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.2)

# Number input: feature values for prediction
distance = st.number_input("Distance (km)", 0.0, 50.0, 5.0)
prep_time = st.number_input("Prep time (min)", 0, 60, 10)

# Columns: side by side
col1, col2 = st.columns(2)
col1.metric("Model", model)
col2.metric("Test size", test_size)

# File upload and dataframe
file = st.file_uploader("Upload CSV", type=["csv"])
if file:
    df = pd.read_csv(file)
    st.dataframe(df.head())
    st.line_chart(df.select_dtypes("number"))

# Predict button with spinner and result
if st.button("Predict"):
    with st.spinner("Predicting..."):
        result = distance * 3 + prep_time  # replace with model.predict()
    st.metric("Predicted delivery time (min)", round(result, 1))
