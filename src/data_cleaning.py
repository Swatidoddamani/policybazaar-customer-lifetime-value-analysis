
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
customers = pd.read_csv(
    RAW_DIR / "da_customer_profiles_synthetic.csv"
)

sales = pd.read_csv(
    RAW_DIR / "da_sales_transactions_synthetic.csv"
)

# Clean customer data
customers.columns = customers.columns.str.strip().str.lower()

customers = customers.drop_duplicates(
    subset="customer_id"
)

customers["signup_date"] = pd.to_datetime(
    customers["signup_date"],
    errors="coerce"
)

customers["age"] = pd.to_numeric(
    customers["age"],
    errors="coerce"
)

customers["annual_income_inr"] = pd.to_numeric(
    customers["annual_income_inr"],
    errors="coerce"
)

# Clean sales data
sales.columns = sales.columns.str.strip().str.lower()

sales = sales.drop_duplicates(
    subset="transaction_id"
)

sales["transaction_date"] = pd.to_datetime(
    sales["transaction_date"],
    errors="coerce"
)

sales["premium_amount_inr"] = pd.to_numeric(
    sales["premium_amount_inr"],
    errors="coerce"
)

sales["commission_amount_inr"] = pd.to_numeric(
    sales["commission_amount_inr"],
    errors="coerce"
)

# Remove invalid essential records
customers = customers.dropna(
    subset=["customer_id", "signup_date"]
)

sales = sales.dropna(
    subset=[
        "transaction_id",
        "customer_id",
        "transaction_date",
        "premium_amount_inr"
    ]
)

# Keep valid non-negative financial amounts
sales = sales[
    (sales["premium_amount_inr"] >= 0) &
    (sales["commission_amount_inr"] >= 0)
]

# Keep transactions belonging to known customers
sales = sales[
    sales["customer_id"].isin(customers["customer_id"])
]

# Save cleaned datasets
customers.to_csv(
    PROCESSED_DIR / "cleaned_customer_profiles.csv",
    index=False
)

sales.to_csv(
    PROCESSED_DIR / "cleaned_sales_transactions.csv",
    index=False
)

print("DATA CLEANING COMPLETED!")

print("\nCleaned customers:", customers.shape)
print("Cleaned sales:", sales.shape)

print("\nCustomer missing values:")
print(customers.isnull().sum())

print("\nSales missing values:")
print(sales.isnull().sum())

print("\nCleaned files saved in data/processed/")
