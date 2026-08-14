"""
Experiment 4B: Hypothesis Testing - Z-test on the UCI Diabetes dataset to
check whether the mean Glucose level significantly differs from 100.
"""

import pandas as pd
from statsmodels.stats.weightstats import ztest

# Load Dataset
uci_diabetes = pd.read_csv("../datasets/uci_diabetes.csv")

# Perform Z-Test for Glucose (Testing if mean Glucose differs from 100)
z_stat, p_value = ztest(uci_diabetes["Glucose"], value=100)

print(f"Z-Statistic: {z_stat:.4f}")
print(f"P-Value: {p_value:.4f}")

# Interpretation
alpha = 0.05
if p_value < alpha:
    print("Reject the null hypothesis: The mean Glucose level is significantly different from 100.")
else:
    print("Fail to reject the null hypothesis: No significant difference in mean Glucose level.")
