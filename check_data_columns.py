import pandas as pd

df = pd.read_csv("outputs/cleaned_hourly_data.csv")

print("\nHOURLY DATASET COLUMNS")
print(df.columns.tolist())

print("\nFIRST FIVE ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATE COLUMN INFORMATION")
print(df["Date"].head())