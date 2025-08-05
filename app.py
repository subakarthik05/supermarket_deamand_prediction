import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime

st.title("🛒 Supermarket Product Demand Predictor")

# Load Data
df = pd.read_csv("supermarket_sales_data.csv")

# Feature Engineering
df["date"] = pd.to_datetime(df["date"])
df["day_of_week"] = df["date"].dt.dayofweek

# Inputs
product = st.selectbox("Select Product", df["product"].unique())
date = st.date_input("Select Date", datetime.today())
promotion = st.checkbox("Promotion Active?")
location = st.selectbox("Store Location", df["store_location"].unique())

# Filter for selected product
df_filtered = df[df["product"] == product]

# Prepare data
X = df_filtered[["day_of_week", "promotion"]]
X = pd.get_dummies(X.join(df_filtered[["store_location"]]), drop_first=True)
y = df_filtered["demand"]

# Train model
model = RandomForestRegressor()
model.fit(X, y)

# Predict
input_day = pd.to_datetime(date).dayofweek
input_df = pd.DataFrame([{
    "day_of_week": input_day,
    "promotion": int(promotion),
    "store_location": location
}])
input_df = pd.get_dummies(input_df, columns=["store_location"], drop_first=True)

# Match training columns
for col in X.columns:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[X.columns]

# Predict demand
predicted_demand = model.predict(input_df)[0]
st.success(f"📦 Predicted Demand for {product} on {date}: **{int(predicted_demand)} units**")