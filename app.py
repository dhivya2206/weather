import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# load dataset
data = pd.read_csv("weather.csv")

# features and target
X = data[['precipitation','temp_max','temp_min','wind']]
y = data['weather']

# split data
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# train model
model = DecisionTreeClassifier()
model.fit(X_train,y_train)

# UI Title
st.title("Weather Prediction App")

st.write("Enter Weather Details")

# user inputs
precipitation = st.number_input("Precipitation")
temp_max = st.number_input("Max Temperature")
temp_min = st.number_input("Min Temperature")
wind = st.number_input("Wind Speed")

# prediction button
if st.button("Predict Weather"):

    prediction = model.predict([[precipitation,temp_max,temp_min,wind]])

    st.success(f"Predicted Weather: {prediction[0]}")