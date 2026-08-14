"""
Experiment 2B: Exploring Pandas DataFrame operations - loading data, inspection,
missing values, transformations, filtering, grouping, sorting, and saving results.

Dataset: ../datasets/apps.csv
"""

import pandas as pd

# Load dataset into a DataFrame
df = pd.read_csv('../datasets/apps.csv')

# Display first and last few rows
print("First 5 rows:\n", df.head())
print("\nLast 5 rows:\n", df.tail())

# Check data types and general info
print("\nDataFrame Info:")
df.info()

# Summary statistics
print("\nSummary statistics:\n", df.describe())

# Handle missing values (fill numeric columns with their mean)
numeric_cols = df.select_dtypes(include='number').columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Create a new column based on an existing column
df['Reviews_per_Install'] = df['Reviews'] / df['Installs']

# Create a Series and perform operations
series = df['Rating']
print("\nSeries addition (Rating + 1):\n", series + 1)

# Filter rows based on conditions applied to multiple columns
filtered_df = df[(df['Rating'] > 4.0) & (df['Installs'] < 10000000)]
print("\nFiltered DataFrame (Rating > 4.0 and Installs < 10,000,000):\n", filtered_df)

# Grouping and aggregation
grouped = df.groupby('Category')['Rating'].mean()
print("\nGrouped mean Rating by Category:\n", grouped)

# Sorting
df_sorted = df.sort_values(by='Installs', ascending=False)
print("\nSorted DataFrame (by Installs):\n", df_sorted)

# Boolean masking
masked_df = df[df['Installs'] > df['Installs'].median()]
print("\nMasked DataFrame (Installs above median):\n", masked_df)

# Remove duplicates and drop missing values
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# Create a new DataFrame with selected columns
subset_df = df[['App', 'Rating']]

# Save the new DataFrame to a CSV file
subset_df.to_csv('filtered_data.csv', index=False)

# Compute summary statistics
print("\nTotal Reviews:", df['Reviews'].sum())
print("Mean Rating:", df['Rating'].mean())
print("Standard Deviation of Rating:", df['Rating'].std())
