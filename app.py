import streamlit as st
import pickle

# Load model
model = pickle.load(open('model.pkl', 'rb'))

st.title("Employee Turnover Prediction")

age = st.number_input("Enter Age")
salary = st.number_input("Enter Salary")
experience = st.number_input("Enter Experience")

if st.button("Predict"):
    result = model.predict([[age, salary, experience]])
    
    if result[0] == 1:
        st.write("Employee may leave")
    else:
        st.write("Employee will stay")
