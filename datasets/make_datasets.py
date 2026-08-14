"""
Generates the sample datasets used across experiments 2-5:
- datasets/uci_diabetes.csv
- datasets/pima_diabetes.csv
- datasets/iris.csv
- datasets/apps.csv          (small Google-Play-style dataset for Experiment 2B)
- datasets/products.xlsx     (small Excel dataset for Experiment 2C)
- datasets/glucose_timeseries.csv (for Experiment 5C)

Run once: python make_datasets.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)

def make_diabetes_df(n=200):
    glucose = np.random.randint(70, 200, n)
    blood_pressure = np.random.randint(50, 122, n)
    skin_thickness = np.random.randint(0, 50, n)
    insulin = np.random.randint(0, 300, n)
    bmi = np.random.uniform(18, 45, n)
    dpf = np.random.uniform(0.08, 2.5, n)
    age = np.random.randint(21, 81, n)
    risk = (glucose > 140).astype(int) + (bmi > 30).astype(int) + (age > 45).astype(int)
    outcome = (risk >= 2).astype(int)
    return pd.DataFrame({
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
        "Outcome": outcome,
    })

uci_diabetes = make_diabetes_df(200)
uci_diabetes.to_csv("uci_diabetes.csv", index=False)

pima_diabetes = make_diabetes_df(200)
pima_diabetes.to_csv("pima_diabetes.csv", index=False)

# Iris dataset (classic values via sklearn to keep it authentic)
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
iris_df = iris.frame.copy()
iris_df["species"] = iris_df["target"].map(dict(enumerate(iris.target_names)))
iris_df = iris_df.drop(columns=["target"])
iris_df.to_csv("iris.csv", index=False)

# Small "apps" dataset for Pandas experiment
apps = pd.DataFrame({
    "App": ["Photo Editor", "Coloring Book", "U Launcher Lite", "Sketch", "Pixel Draw"],
    "Category": ["ART_AND_DESIGN"] * 5,
    "Rating": [4.1, 3.9, 4.7, 4.5, 4.3],
    "Reviews": [159, 967, 87510, 215644, 967],
    "Installs": [10000, 500000, 5000000, 50000000, 100000],
    "Type": ["Free"] * 5,
    "Price": [0, 0, 0, 0, 0],
})
apps.to_csv("apps.csv", index=False)

# Small Excel dataset for reading-from-Excel experiment
products = pd.DataFrame({
    "Product": ["Laptop", "Smartphone", "Tablet", "Headphones"],
    "Price": [1000, 800, 500, 100],
    "Quantity": [5, 8, 10, 15],
})
products.to_excel("products.xlsx", sheet_name="Sheet1", index=False)

# Time series dataset - simulated glucose readings over 200 days with trend + weekly seasonality
days = 200
t = np.arange(days)
trend = 120 + 0.05 * t
seasonality = 10 * np.sin(2 * np.pi * t / 7)
noise = np.random.normal(0, 8, days)
glucose_ts = trend + seasonality + noise
ts_df = pd.DataFrame({"Day": t, "Glucose": glucose_ts})
ts_df.to_csv("glucose_timeseries.csv", index=False)

print("All datasets generated successfully.")
