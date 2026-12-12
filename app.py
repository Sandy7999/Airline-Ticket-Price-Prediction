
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

    # Predict selected flight price
    prediction = model.predict(input_data)[0]

    st.success("Predicted Ticket Price")
    st.subheader("₹ " + str(round(prediction, 2)))

    # Compare different booking days
    booking_days = [5, 10, 15, 20, 30, 45, 60]
    predicted_prices = []

    for day in booking_days:
        input_data['days_left'] = day
        price = model.predict(input_data)[0]
        predicted_prices.append(round(price, 2))

    # Create comparison table
    comparison = pd.DataFrame({
        'Days Before Departure': booking_days,
        'Predicted Price (₹)': predicted_prices
    })

    st.subheader("Booking Time Comparison")
    st.dataframe(comparison, use_container_width=True)

    
    # Find cheapest booking window
    lowest_price = min(predicted_prices)

    best_days = [
        booking_days[i]
        for i in range(len(booking_days))
        if predicted_prices[i] == lowest_price
    ]

    st.subheader("Best Time to Book")

    st.success(
        f"Lowest estimated fare: ₹{lowest_price}\n\n"
        f"Best booking windows: {', '.join(map(str, best_days))} days before departure"
    )

    # Display price graph
    st.subheader("Flight Price vs Booking Days")
    chart_data = comparison.set_index('Days Before Departure')
    st.line_chart(chart_data)

