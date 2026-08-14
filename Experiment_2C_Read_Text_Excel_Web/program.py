"""
Experiment 2C: Reading data from text files, Excel, and the web using Pandas.
"""

import pandas as pd

# Read data from a CSV (text) file
text_df = pd.read_csv('../datasets/apps.csv')

# Read data from an Excel file
excel_df = pd.read_excel('../datasets/products.xlsx', sheet_name='Sheet1')

# Read data from a web-based source
web_df = pd.read_csv('https://raw.githubusercontent.com/cs109/2014_data/master/countries.csv')

# Display data
print("Text (CSV) data:\n", text_df.head())
print("\nExcel data:\n", excel_df.head())
print("\nWeb data:\n", web_df.head())

# Handle missing values
text_df = text_df.ffill()
excel_df = excel_df.bfill()
web_df = web_df.dropna()

# Save processed data
text_df.to_csv('processed_text.csv', index=False)
excel_df.to_excel('processed_excel.xlsx', index=False)

print("\nProcessed files saved: processed_text.csv, processed_excel.xlsx")
