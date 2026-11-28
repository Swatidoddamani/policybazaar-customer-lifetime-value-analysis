
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CUSTOMER_FILE = DATA_DIR / "cleaned_customer_profiles.csv"
SALES_FILE = DATA_DIR / "cleaned_sales_transactions.csv"

# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("\n========== RFM ANALYSIS ==========")

customers = pd.read_csv(CUSTOMER_FILE)
sales = pd.read_csv(SALES_FILE)

print("Customer dataset loaded:", customers.shape)
print("Sales dataset loaded:", sales.shape)

# ==========================================
# 3. CONVERT DATE COLUMNS
# ==========================================

customers["signup_date"] = pd.to_datetime(
    customers["signup_date"].astype(str),
    errors="coerce"
)

sales["transaction_date"] = pd.to_datetime(
    sales["transaction_date"].astype(str),
    errors="coerce"
)

# Remove rows with invalid transaction dates
sales = sales.dropna(subset=["transaction_date"])

# Convert financial columns to numeric
sales["premium_amount_inr"] = pd.to_numeric(
    sales["premium_amount_inr"],
    errors="coerce"
).fillna(0)

# ==========================================
# 4. FILTER SUCCESSFUL TRANSACTIONS
# ==========================================

successful_sales = sales[
    sales["transaction_status"].astype(str).str.strip().str.lower()
    == "successful"
].copy()

if successful_sales.empty:
    raise ValueError(
        "No successful transactions found. Check transaction_status values."
    )

# Reference date for recency calculation
reference_date = (
    successful_sales["transaction_date"].max()
    + pd.Timedelta(days=1)
)

print("\nReference date:", reference_date.date())
print("Successful transactions:", len(successful_sales))

# ==========================================
# 5. CALCULATE RFM VALUES
# ==========================================

rfm = successful_sales.groupby("customer_id").agg(
    Recency=(
        "transaction_date",
        lambda dates: (reference_date - dates.max()).days
    ),
    Frequency=("transaction_id", "count"),
    Monetary=("premium_amount_inr", "sum")
).reset_index()

# ==========================================
# 6. INCLUDE ALL CUSTOMERS
# ==========================================

rfm = customers[["customer_id"]].merge(
    rfm,
    on="customer_id",
    how="left"
)

# Calculate fallback recency for customers
# who have no successful transactions

signup_dates = customers.set_index(
    "customer_id"
)["signup_date"]

signup_recency = (
    reference_date - signup_dates
).dt.days

signup_recency = signup_recency.fillna(0).clip(lower=0)

# Match signup-based recency using customer ID
fallback_recency = rfm["customer_id"].map(signup_recency)

rfm["Recency"] = rfm["Recency"].fillna(
    fallback_recency
).fillna(0)

# Fill missing purchase values
rfm["Frequency"] = rfm["Frequency"].fillna(0)
rfm["Monetary"] = rfm["Monetary"].fillna(0)

# Ensure correct data types
rfm["Recency"] = rfm["Recency"].round().astype(int)
rfm["Frequency"] = rfm["Frequency"].astype(int)
rfm["Monetary"] = rfm["Monetary"].astype(float)

# ==========================================
# 7. CALCULATE RFM SCORES
# ==========================================

# Rank is used to handle repeated values
# while dividing customers into five groups.

rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    5,
    labels=[5, 4, 3, 2, 1]
).astype(int)

rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

# ==========================================
# 8. COMBINED RFM SCORE
# ==========================================

rfm["RFM_Score"] = (
    rfm["R_Score"].astype(str)
    + rfm["F_Score"].astype(str)
    + rfm["M_Score"].astype(str)
)

# ==========================================
# 9. CUSTOMER CATEGORISATION
# ==========================================

def categorize_customer(row):

    if row["Frequency"] == 0:
        return "No Successful Purchase"

    elif row["R_Score"] >= 4 and row["F_Score"] >= 4:
        return "Champions"

    elif row["R_Score"] >= 3 and row["F_Score"] >= 3:
        return "Loyal Customers"

    elif row["R_Score"] <= 2 and row["F_Score"] >= 3:
        return "At Risk"

    elif row["R_Score"] >= 4 and row["F_Score"] <= 2:
        return "New Customers"

    else:
        return "Potential Customers"


rfm["RFM_Category"] = rfm.apply(
    categorize_customer,
    axis=1
)

# ==========================================
# 10. SAVE RFM RESULTS
# ==========================================

output_file = REPORT_DIR / "rfm_analysis.csv"

rfm.to_csv(
    output_file,
    index=False
)

# ==========================================
# 11. DISPLAY SUMMARY
# ==========================================

print("\n========== RFM RESULTS ==========")

print("\nTotal customers analysed:", len(rfm))

print("\nRFM Summary:")
print(
    rfm[["Recency", "Frequency", "Monetary"]].describe()
)

print("\nCustomer category distribution:")
print(
    rfm["RFM_Category"].value_counts()
)

print("\nSample RFM records:")
print(rfm.head(10).to_string(index=False))

print("\nMissing values:")
print(
    rfm[["Recency", "Frequency", "Monetary"]].isnull().sum()
)

print("\nRFM analysis completed successfully!")
print("Output saved at:", output_file)
