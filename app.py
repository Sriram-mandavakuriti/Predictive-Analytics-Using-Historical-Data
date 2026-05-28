import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
import numpy as np

# Page configuration
st.set_page_config(page_title="Predictive Analytics Dashboard", layout="wide")

# Title
st.title("📈 Predictive Analytics Using Historical Data")

# Load dataset
df = pd.read_csv("data/historical_data.csv")

# Add numeric month index
df["MonthIndex"] = np.arange(1, len(df) + 1)

# Features and target
X = df[["MonthIndex"]]
y = df["Sales"]

# Train Linear Regression Model
model = LinearRegression()
model.fit(X, y)

# Predictions
df["PredictedSales"] = model.predict(X)

# Predict next 3 months
future_months = np.array([[13], [14], [15]])
future_predictions = model.predict(future_months)

future_df = pd.DataFrame({
    "Month": ["Next Month 1", "Next Month 2", "Next Month 3"],
    "PredictedSales": future_predictions
})

# KPIs
total_sales = df["Sales"].sum()
average_sales = df["Sales"].mean()
predicted_growth = future_predictions[-1] - df["Sales"].iloc[-1]

col1, col2, col3 = st.columns(3)

col1.metric("Total Historical Sales", f"${total_sales:,.0f}")
col2.metric("Average Monthly Sales", f"${average_sales:,.0f}")
col3.metric("Predicted Growth", f"${predicted_growth:,.0f}")

# Historical vs Predicted Chart
st.subheader("📊 Historical vs Predicted Sales")

fig1 = px.line(
    df,
    x="Month",
    y=["Sales", "PredictedSales"],
    markers=True,
    title="Sales Trend Analysis"
)

st.plotly_chart(fig1, use_container_width=True)

# Future Forecast
st.subheader("🔮 Future Sales Forecast")

fig2 = px.bar(
    future_df,
    x="Month",
    y="PredictedSales",
    title="Predicted Future Sales"
)

st.plotly_chart(fig2, use_container_width=True)

# Raw Data
st.subheader("📄 Historical Dataset")

st.dataframe(df)

# Forecast Table
st.subheader("📌 Future Predictions")

st.dataframe(future_df)