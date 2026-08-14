"""
Experiment 3D: Comparison of Analysis Results Between UCI and Pima Diabetes
Datasets - compares univariate statistics and regression model performance.
"""

import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score

# Load the Datasets
uci_diabetes = pd.read_csv("../datasets/uci_diabetes.csv")
pima_diabetes = pd.read_csv("../datasets/pima_diabetes.csv")

numerical_columns = ["Glucose", "BloodPressure", "BMI", "Age"]

def univariate_summary(df):
    stats = {}
    for col in numerical_columns:
        stats[col] = {
            "Mean": np.mean(df[col]),
            "Median": np.median(df[col]),
            "Variance": np.var(df[col], ddof=1),
            "Std Dev": np.std(df[col], ddof=1),
            "Skewness": skew(df[col]),
            "Kurtosis": kurtosis(df[col]),
        }
    return pd.DataFrame(stats).T

uci_stats = univariate_summary(uci_diabetes)
pima_stats = univariate_summary(pima_diabetes)

print("Comparison of Univariate Analysis Results:")
print("\nUCI Diabetes Dataset Statistics:\n", uci_stats)
print("\nPima Indians Diabetes Dataset Statistics:\n", pima_stats)

# Compare Multiple-Regression (BMI prediction) R² between datasets
def regression_r2(df):
    X = df[["Glucose", "BloodPressure", "Age"]]
    y = df["BMI"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    return r2_score(y_test, model.predict(X_test))

# Compare Logistic Regression accuracy between datasets
def logistic_accuracy(df):
    X = df[["Glucose", "BloodPressure", "BMI", "Age"]]
    y = df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression().fit(X_train, y_train)
    return accuracy_score(y_test, model.predict(X_test))

uci_r2 = regression_r2(uci_diabetes)
pima_r2 = regression_r2(pima_diabetes)
uci_accuracy = logistic_accuracy(uci_diabetes) * 100
pima_accuracy = logistic_accuracy(pima_diabetes) * 100

print(f"\nMultiple Regression R² Scores: UCI - {uci_r2:.4f}, Pima - {pima_r2:.4f}")
print(f"Logistic Regression Accuracy: UCI - {uci_accuracy:.1f}%, Pima - {pima_accuracy:.1f}%")
