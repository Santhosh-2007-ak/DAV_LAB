"""
Experiment 4C: Performing an independent T-test on the UCI Diabetes and Pima
Indians Diabetes datasets to compare means of Glucose, BloodPressure, and BMI.
"""

import pandas as pd
from scipy.stats import ttest_ind

# Load the Datasets
uci_diabetes = pd.read_csv("../datasets/uci_diabetes.csv")
pima_diabetes = pd.read_csv("../datasets/pima_diabetes.csv")

# Select Relevant Numerical Columns
numerical_columns = ["Glucose", "BloodPressure", "BMI"]

# Perform Independent T-test
t_test_results = {}
for col in numerical_columns:
    t_stat, p_value = ttest_ind(uci_diabetes[col], pima_diabetes[col], equal_var=False)
    t_test_results[col] = {"T-statistic": t_stat, "P-value": p_value}

t_test_df = pd.DataFrame(t_test_results).T

print("\nT-test Results:\n", t_test_df)
