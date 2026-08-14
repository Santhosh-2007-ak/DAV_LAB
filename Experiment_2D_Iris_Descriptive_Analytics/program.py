"""
Experiment 2D: Exploring Descriptive Analytics Using the Iris Dataset.
"""

import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening a GUI window
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('../datasets/iris.csv')

# Display basic information and summary statistics
print("Basic Information:")
print(df.info())
print("\nSummary Statistics:")
print(df.describe())

# Perform univariate analysis - species count
print("\nSpecies Count:")
print(df['species'].value_counts())

# Visualize data distributions using histograms
df.hist(figsize=(8, 6), edgecolor='black')
plt.suptitle('Feature Distributions')
plt.savefig('feature_distributions.png')
plt.close()

# Boxplot for Sepal Length
sns.boxplot(data=df, x='species', y='sepal length (cm)')
plt.title('Sepal Length Comparison')
plt.savefig('sepal_length_comparison.png')
plt.close()

# Pairplot to analyze feature relationships
sns.pairplot(df, hue='species')
plt.savefig('pairplot.png')
plt.close()

print("\nPlots saved: feature_distributions.png, sepal_length_comparison.png, pairplot.png")
