import streamlit as st
import pandas as pd
import joblib

st.markdown("""

""", unsafe_allow_html=True)
# Load model & accuracy
model = joblib.load("model.pkl")
accuracy = joblib.load("accuracy.pkl")

# =========================
# SIDEBAR
# =========================
st.sidebar.title("🫀 Medvision")
st.sidebar.markdown("### Heart Disease Prediction")

st.sidebar.info("""
**Project Name:** Medvision  
**Module:** Heart Disease Prediction  

This app predicts whether a person has heart disease based on medical inputs.

Developed using:
- Python
- Machine Learning
- Streamlit
""")

# =========================
# TITLE
# =========================
st.title("❤️ Medvision - Heart Disease Prediction")

st.markdown("### Enter Patient Details")


# =========================
# INPUTS (SIDE BY SIDE)
# =========================

col1, col2 = st.columns(2)

with col1:
    Age = st.number_input("Age", min_value=0, max_value=120, step=1)
    ChestPainType = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
    Cholesterol = st.number_input("Cholesterol", min_value=0, step=1)
    RestingECG = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    Oldpeak = st.number_input("Oldpeak", min_value=0.0)

with col2:
    Sex = st.selectbox("Sex", ["M", "F"])
    RestingBP = st.number_input("Resting BP", min_value=0, step=1)
    FastingBS = st.selectbox("Fasting Blood Sugar >120", [0, 1])
    MaxHR = st.number_input("Max Heart Rate", min_value=0, step=1)
    ExerciseAngina = st.selectbox("Exercise Angina", ["Y", "N"])
    ST_Slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# =========================
# PREDICT BUTTON
# =========================

if st.button("🔍 Predict"):

    input_data = pd.DataFrame({
        "Age": [Age],
        "Sex": [Sex],
        "ChestPainType": [ChestPainType],
        "RestingBP": [RestingBP],
        "Cholesterol": [Cholesterol],
        "FastingBS": [FastingBS],
        "RestingECG": [RestingECG],
        "MaxHR": [MaxHR],
        "ExerciseAngina": [ExerciseAngina],
        "Oldpeak": [Oldpeak],
        "ST_Slope": [ST_Slope]
    })

    # Encoding
    input_data = pd.get_dummies(input_data)

    # Match columns
    input_data = input_data.reindex(columns=model.feature_names_in_, fill_value=0)

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ Heart Disease Detected")
    else:
        st.success("✅ Person is Healthy (No Heart Disease)")

    # Show accuracy
    st.warning(f"📊 Model Accuracy: {accuracy*100:.2f}%")

# =========================
# CSV UPLOAD
# =========================

st.markdown("---")
st.header("📂 Upload CSV File")

file = st.file_uploader("Upload CSV", type=["csv"])

if file is not None:
    data = pd.read_csv(file)

    st.write("Uploaded Data:")
    st.dataframe(data)

    data_encoded = pd.get_dummies(data)
    data_encoded = data_encoded.reindex(columns=model.feature_names_in_, fill_value=0)

    predictions = model.predict(data_encoded)
    data["Prediction"] = predictions

    st.write("Results:")
    st.dataframe(data)

    csv = data.to_csv(index=False).encode("utf-8")

    st.download_button("Download Results", csv, "predictions.csv")