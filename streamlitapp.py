import streamlit as st
import numpy as np
import pickle

st.title("Titanic Survival Prediction System")

# Load model and scaler
model, scaler = pickle.load(open("model/titanic_survival_model.pkl", "rb"))

st.write("Enter passenger details below:")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0)
fare = st.number_input("Fare", min_value=0.0, value=10.0)
embarked = st.selectbox("Embarked", ["S", "C", "Q"])

# Encode inputs
sex = 0 if sex == "male" else 1
embarked = {"S": 0, "C": 1, "Q": 2}[embarked]

input_data = np.array([[pclass, sex, age, fare, embarked]])
input_data = scaler.transform(input_data)

if st.button("Predict"):
    prediction = model.predict(input_data)
    if prediction[0] == 1:
        st.success("Survived")
    else:
        st.error("Did Not Survive")
