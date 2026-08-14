"""
Experiment 3B: Bivariate Analysis - Linear Regression (Glucose vs BMI) and
Logistic Regression (predicting diabetes Outcome) on the UCI and Pima
Indians Diabetes datasets.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score

# Load the Datasets
uci_diabetes = pd.read_csv("../datasets/uci_diabetes.csv")
pima_diabetes = pd.read_csv("../datasets/pima_diabetes.csv")

print("UCI Diabetes Dataset Sample:\n", uci_diabetes.head())
print("\nPima Indians Diabetes Dataset Sample:\n", pima_diabetes.head())

# Perform Linear Regression (Glucose vs. BMI)
def linear_regression_analysis(df, x_column, y_column, plot_name):
    X = df[[x_column]]
    Y = df[y_column]

    model = LinearRegression()
    model.fit(X, Y)
    Y_pred = model.predict(X)

    r2 = r2_score(Y, Y_pred)
    print(f"\nLinear Regression (Predicting {y_column} using {x_column}):")
    print(f"R² Score: {r2:.4f}")

    plt.figure()
    plt.scatter(X, Y, color='blue', label='Actual Data')
    plt.plot(X, Y_pred, color='red', linewidth=2, label='Regression Line')
    plt.xlabel(x_column)
    plt.ylabel(y_column)
    plt.title(f"Linear Regression: {x_column} vs. {y_column}")
    plt.legend()
    plt.savefig(plot_name)
    plt.close()

linear_regression_analysis(uci_diabetes, "Glucose", "BMI", "uci_linear_regression.png")
linear_regression_analysis(pima_diabetes, "Glucose", "BMI", "pima_linear_regression.png")

# Perform Logistic Regression (Predicting Diabetes)
def logistic_regression_analysis(df, features, target):
    X = df[features]
    Y = df[target]

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)

    accuracy = accuracy_score(Y_test, Y_pred)
    print(f"\nLogistic Regression (Predicting {target} using {features}):")
    print(f"Accuracy Score: {accuracy:.4f}")

features = ["Glucose", "BloodPressure", "BMI", "Age"]
target = "Outcome"

logistic_regression_analysis(uci_diabetes, features, target)
logistic_regression_analysis(pima_diabetes, features, target)
