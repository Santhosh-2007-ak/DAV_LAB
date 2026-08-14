"""
Experiment 5A: Building and Validating Linear Regression Models on the UCI
and Pima Indians Diabetes datasets (predicting Age from Glucose, BloodPressure, BMI).
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Load the Datasets
uci_diabetes = pd.read_csv("../datasets/uci_diabetes.csv")
pima_diabetes = pd.read_csv("../datasets/pima_diabetes.csv")

# Select Features and Target Variable
features = ["Glucose", "BloodPressure", "BMI"]
target = "Age"

X_uci = uci_diabetes[features]
y_uci = uci_diabetes[target]
X_pima = pima_diabetes[features]
y_pima = pima_diabetes[target]

# Split Data into Training and Testing Sets (80%-20%)
X_train_uci, X_test_uci, y_train_uci, y_test_uci = train_test_split(
    X_uci, y_uci, test_size=0.2, random_state=42)
X_train_pima, X_test_pima, y_train_pima, y_test_pima = train_test_split(
    X_pima, y_pima, test_size=0.2, random_state=42)

# Train the Linear Regression Models
model_uci = LinearRegression().fit(X_train_uci, y_train_uci)
model_pima = LinearRegression().fit(X_train_pima, y_train_pima)

# Make Predictions
y_pred_uci = model_uci.predict(X_test_uci)
y_pred_pima = model_pima.predict(X_test_pima)

# Evaluate Model Performance
r2_uci = r2_score(y_test_uci, y_pred_uci)
mse_uci = mean_squared_error(y_test_uci, y_pred_uci)
mae_uci = mean_absolute_error(y_test_uci, y_pred_uci)

r2_pima = r2_score(y_test_pima, y_pred_pima)
mse_pima = mean_squared_error(y_test_pima, y_pred_pima)
mae_pima = mean_absolute_error(y_test_pima, y_pred_pima)

print("UCI Diabetes Dataset - Linear Regression Results:")
print(f"R² Score: {r2_uci:.4f}, MSE: {mse_uci:.4f}, MAE: {mae_uci:.4f}")

print("\nPima Indians Diabetes Dataset - Linear Regression Results:")
print(f"R² Score: {r2_pima:.4f}, MSE: {mse_pima:.4f}, MAE: {mae_pima:.4f}")
