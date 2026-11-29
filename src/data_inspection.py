
import pandas as pd

# Load the dataset
file_path = "data/raw/extracted/Wholesale customers data.csv"
df = pd.read_csv(file_path)

print("\nDATASET SHAPE")
print(df.shape)

print("\nFIRST FIVE ROWS")
print(df.head())

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

print("\nSTATISTICAL SUMMARY")
print(df.describe().round(2))
