
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw")

file_path = DATA_PATH / "da_fintech_transactions.csv"

df = pd.read_csv(file_path)

print("\nDATASET LOADED SUCCESSFULLY!")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())
