
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

# Load datasets
customers = pd.read_csv(
    DATA_DIR / "da_customer_profiles_synthetic.csv"
)

sales = pd.read_csv(
    DATA_DIR / "da_sales_transactions_synthetic.csv"
)

# Inspect customer dataset
print("\n========== CUSTOMER PROFILES ==========")

print("\nShape:")
print(customers.shape)

print("\nFirst 5 rows:")
print(customers.head())

print("\nColumn names:")
print(customers.columns.tolist())

print("\nMissing values:")
print(customers.isnull().sum())

print("\nDuplicate records:")
print(customers.duplicated().sum())

print("\nUnique customers:")
print(customers["customer_id"].nunique())


# Inspect sales dataset
print("\n========== SALES TRANSACTIONS ==========")

print("\nShape:")
print(sales.shape)

print("\nFirst 5 rows:")
print(sales.head())

print("\nColumn names:")
print(sales.columns.tolist())

print("\nMissing values:")
print(sales.isnull().sum())

print("\nDuplicate records:")
print(sales.duplicated().sum())

print("\nUnique customers:")
print(sales["customer_id"].nunique())


# Check customer matching
print("\n========== CUSTOMER MATCHING ==========")

matched = sales["customer_id"].isin(
    customers["customer_id"]
).sum()

print("Matched transactions:", matched)
print("Unmatched transactions:", len(sales) - matched)

print("\nDATASET INSPECTION COMPLETED!")
