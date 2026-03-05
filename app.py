import streamlit as st
import pickle
import numpy as np

# Load model
with open("academic_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🎓 Academic Warning Prediction")

st.write("Nhập thông tin sinh viên:")

Count_F = st.number_input("Count_F", 0, 20)
Training_Score_Mixed = st.number_input("Training_Score_Mixed", 0.0, 100.0)
Tuition_Debt = st.number_input("Tuition_Debt", 0.0, 10000000.0)
English_Level = st.number_input("English_Level", 0, 5)
Club_Member = st.number_input("Club_Member", 0, 1)
Age = st.number_input("Age", 16, 40)
Admission_Mode = st.number_input("Admission_Mode", 0, 5)
Att_Subject_01 = st.number_input("Att_Subject_01", 0.0, 10.0)
Att_Subject_02 = st.number_input("Att_Subject_02", 0.0, 10.0)
Att_Subject_03 = st.number_input("Att_Subject_03", 0.0, 10.0)

if st.button("Predict"):
    input_data = np.array([[Count_F,
                            Training_Score_Mixed,
                            Tuition_Debt,
                            English_Level,
                            Club_Member,
                            Age,
                            Admission_Mode,
                            Att_Subject_01,
                            Att_Subject_02,
                            Att_Subject_03]])

    prediction = model.predict(input_data)

    st.success(f"Kết quả dự đoán: {prediction[0]}")