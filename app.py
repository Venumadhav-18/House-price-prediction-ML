import streamlit as st
import pickle
import pandas as pd

model = pickle.load(open("house_price_model.pkl","rb"))
encoder = pickle.load(open("encoder.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))

st.title("House Price Prediction")

area = st.number_input("Area")
bedrooms = st.number_input("Bedrooms")
bathrooms = st.number_input("Bathrooms")
stories = st.number_input("Stories")

mainroad = st.selectbox("Main Road",["yes","no"])
guestroom = st.selectbox("Guest Room",["yes","no"])
basement = st.selectbox("Basement",["yes","no"])
hotwaterheating = st.selectbox("Hot Water Heating",["yes","no"])
airconditioning = st.selectbox("Air Conditioning",["yes","no"])
parking = st.number_input("Parking")
prefarea = st.selectbox("Preferred Area",["yes","no"])
furnishingstatus = st.selectbox(
"Furnishing Status",
["furnished","semi-furnished","unfurnished"]
)

if st.button("Predict"):

    data = pd.DataFrame({
        "area":[area],
        "bedrooms":[bedrooms],
        "bathrooms":[bathrooms],
        "stories":[stories],
        "mainroad":[mainroad],
        "guestroom":[guestroom],
        "basement":[basement],
        "hotwaterheating":[hotwaterheating],
        "airconditioning":[airconditioning],
        "parking":[parking],
        "prefarea":[prefarea],
        "furnishingstatus":[furnishingstatus]
    })

    data = encoder.transform(data)
    data = scaler.transform(data)

    prediction = model.predict(data)

    st.success(f"Predicted Price: {prediction[0]}")