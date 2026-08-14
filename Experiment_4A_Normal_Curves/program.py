"""
Experiment 4A: Data Visualization - Normal Curves on the UCI Diabetes dataset
for Glucose and BMI.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

# Load Dataset
uci_diabetes = pd.read_csv("../datasets/uci_diabetes.csv")

plt.figure(figsize=(12, 5))

# Normal Curve for Glucose
plt.subplot(1, 2, 1)
sns.histplot(uci_diabetes["Glucose"], kde=True, stat="density", linewidth=0)
x = np.linspace(uci_diabetes["Glucose"].min(), uci_diabetes["Glucose"].max(), 100)
plt.plot(x, norm.pdf(x, uci_diabetes["Glucose"].mean(), uci_diabetes["Glucose"].std()), 'r')
plt.title("Normal Curve - Glucose")

# Normal Curve for BMI
plt.subplot(1, 2, 2)
sns.histplot(uci_diabetes["BMI"], kde=True, stat="density", linewidth=0)
x = np.linspace(uci_diabetes["BMI"].min(), uci_diabetes["BMI"].max(), 100)
plt.plot(x, norm.pdf(x, uci_diabetes["BMI"].mean(), uci_diabetes["BMI"].std()), 'r')
plt.title("Normal Curve - BMI")

plt.savefig("normal_curves.png")
plt.close()

print("Glucose - Mean:", uci_diabetes["Glucose"].mean(), "Std Dev:", uci_diabetes["Glucose"].std())
print("BMI - Mean:", uci_diabetes["BMI"].mean(), "Std Dev:", uci_diabetes["BMI"].std())
print("\nPlot saved: normal_curves.png")
