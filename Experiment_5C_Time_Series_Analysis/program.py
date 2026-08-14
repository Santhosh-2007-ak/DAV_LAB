"""
Experiment 5C: Time Series Analysis on simulated glucose readings -
trend/seasonality decomposition, moving average smoothing, and ARIMA forecasting.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA

# Load the Dataset
diabetes_data = pd.read_csv("../datasets/glucose_timeseries.csv")

print(diabetes_data.head())

# Plot Time Series Data
plt.figure(figsize=(12, 5))
plt.plot(diabetes_data['Glucose'], label="Glucose Level", color='blue')
plt.xlabel("Day")
plt.ylabel("Glucose Level")
plt.title("Time Series of Glucose Levels")
plt.legend()
plt.savefig("time_series.png")
plt.close()

# Decompose Time Series into Trend, Seasonality, and Residuals
decomposition = seasonal_decompose(diabetes_data['Glucose'], model='additive', period=7)
fig, axes = plt.subplots(3, 1, figsize=(12, 8))
decomposition.trend.plot(ax=axes[0], title="Trend Component")
decomposition.seasonal.plot(ax=axes[1], title="Seasonal Component")
decomposition.resid.plot(ax=axes[2], title="Residual Component")
plt.tight_layout()
plt.savefig("decomposition.png")
plt.close()

# Apply Moving Average for Smoothing
diabetes_data['Glucose_MA'] = diabetes_data['Glucose'].rolling(window=7).mean()
plt.figure(figsize=(12, 5))
plt.plot(diabetes_data['Glucose'], label="Original", alpha=0.5)
plt.plot(diabetes_data['Glucose_MA'], label="7-day Moving Average", color='red')
plt.legend()
plt.title("Moving Average Smoothing")
plt.savefig("moving_average.png")
plt.close()

# Build ARIMA Model for Forecasting
train_size = int(len(diabetes_data) * 0.8)
train = diabetes_data['Glucose'][:train_size]
test = diabetes_data['Glucose'][train_size:]

model = ARIMA(train, order=(5, 1, 0))
fitted_model = model.fit()

forecast = fitted_model.forecast(steps=len(test))

plt.figure(figsize=(12, 5))
plt.plot(range(len(test)), test, label="Actual", color="blue")
plt.plot(range(len(test)), forecast, label="Forecast", color="red")
plt.xlabel("Index")
plt.ylabel("Glucose Level")
plt.title("ARIMA Model Forecasting")
plt.legend()
plt.savefig("arima_forecast.png")
plt.close()

print("\nPlots saved: time_series.png, decomposition.png, moving_average.png, arima_forecast.png")
print("\nForecast for the test period:")
print(forecast)
