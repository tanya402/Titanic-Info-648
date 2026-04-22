
import streamlit as st
import pandas as pd
import pickle 

# Load trained model
model = pickle.load(open("titanic_model.pkl", "rb"))

# Title
st.title("Titanic Survival Prediction App")

# Inputs
st.sidebar.header("Passenger Details")

pclass = st.sidebar.selectbox("Passenger Class", [1, 2, 3])
sex = st.sidebar.selectbox("Sex", ["male", "female"])
age = st.sidebar.slider("Age", 1, 100, 25)
fare = st.sidebar.number_input("Fare", min_value=0.0, value=50.0)

# Show entered data
input_data = pd.DataFrame({
    "Pclass": [pclass],
    "Sex": [sex],
    "Age": [age],
    "Fare": [fare]
})

st.write("### Passenger Information")
st.dataframe(input_data)

# Prediction
if st.button("Predict Survival"):

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Prediction: Passenger Survived")
    else:
        st.error("Prediction: Passenger Did Not Survive")
