"""
Experiment 4D: Perform One-Way ANOVA on the UCI Diabetes and Pima Indians
Diabetes datasets to compare Glucose, BloodPressure, and BMI.
"""

import pandas as pd
from scipy.stats import f_oneway

# Load the Datasets
uci_diabetes = pd.read_csv("../datasets/uci_diabetes.csv")
pima_diabetes = pd.read_csv("../datasets/pima_diabetes.csv")

# Select Relevant Numerical Columns
numerical_columns = ["Glucose", "BloodPressure", "BMI"]

# Perform One-Way ANOVA
anova_results = {}
for col in numerical_columns:
    f_stat, p_value = f_oneway(uci_diabetes[col], pima_diabetes[col])
    anova_results[col] = {"F-statistic": f_stat, "P-value": p_value}

anova_df = pd.DataFrame(anova_results).T

print("\nANOVA Results:\n", anova_df)
