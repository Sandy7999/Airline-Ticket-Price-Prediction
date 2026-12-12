
import streamlit as st
import pandas as pd
import joblib

# Load saved model
data = joblib.load('airline_price_model.pkl')

model = data['model']
features = data['features']
categories = data['categories']

st.title("✈️ Airline Ticket Price Prediction")
st.write("Predict your airline ticket price using Machine Learning.")

st.header("Enter Flight Details")

airline = st.selectbox("Airline", categories['airline'])
source_city = st.selectbox("Source City", categories['source_city'])
destination_city = st.selectbox("Destination City", categories['destination_city'])

departure_time = st.selectbox("Departure Time", categories['departure_time'])
arrival_time = st.selectbox("Arrival Time", categories['arrival_time'])

stops = st.selectbox("Number of Stops", categories['stops'])
flight_class = st.selectbox("Class", categories['class'])

duration = st.number_input("Duration (Hours)", min_value=0.1, value=2.5)
days_left = st.number_input("Days Left Before Departure", min_value=1, value=20)

if st.button("Predict Ticket Price"):

    flight = {
        'airline': airline,
        'source_city': source_city,
        'departure_time': departure_time,
        'stops': stops,
        'arrival_time': arrival_time,
        'destination_city': destination_city,
        'class': flight_class,
        'duration': duration,
        'days_left': days_left
    }

    input_data = pd.DataFrame([flight], columns=features)

    prediction = model.predict(input_data)[0]

    st.success("Predicted Ticket Price")
    st.subheader("₹ " + str(round(prediction, 2)))
