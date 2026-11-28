
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports" / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned datasets
customers = pd.read_csv(
    DATA_DIR / "cleaned_customer_profiles.csv"
)

sales = pd.read_csv(
    DATA_DIR / "cleaned_sales_transactions.csv"
)

# Convert dates
sales["transaction_date"] = pd.to_datetime(
    sales["transaction_date"]
)

customers["signup_date"] = pd.to_datetime(
    customers["signup_date"]
)

# Successful transactions only for revenue analysis
successful_sales = sales[
    sales["transaction_status"] == "Successful"
].copy()

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. General overview
print("\n1. DATASET OVERVIEW")

print("Total customers:", len(customers))
print("Total transactions:", len(sales))
print("Successful transactions:", len(successful_sales))
print("Unique customers:", customers["customer_id"].nunique())

print(
    "Total successful premium (INR):",
    round(successful_sales["premium_amount_inr"].sum(), 2)
)

print(
    "Total commission (INR):",
    round(successful_sales["commission_amount_inr"].sum(), 2)
)

# 2. Policy type analysis
print("\n2. POLICY TYPE ANALYSIS")

policy_analysis = successful_sales.groupby(
    "policy_type"
).agg(
    total_transactions=("transaction_id", "count"),
    total_premium=("premium_amount_inr", "sum"),
    average_premium=("premium_amount_inr", "mean")
).round(2)

print(policy_analysis)

policy_analysis.to_csv(
    BASE_DIR / "reports" / "policy_analysis.csv"
)

# Chart 1: Transactions by policy type
plt.figure(figsize=(9, 5))

policy_analysis["total_transactions"].plot(
    kind="bar"
)

plt.title("Successful Transactions by Policy Type")
plt.xlabel("Policy Type")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "policy_transactions.png"
)
plt.close()

# 3. City-wise customer analysis
print("\n3. CITY-WISE CUSTOMER ANALYSIS")

city_analysis = customers.groupby(
    "city"
).size().sort_values(ascending=False)

print(city_analysis)

plt.figure(figsize=(10, 5))

city_analysis.plot(kind="bar")

plt.title("Customer Distribution by City")
plt.xlabel("City")
plt.ylabel("Number of Customers")
plt.xticks(rotation=35)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "customer_city_distribution.png"
)
plt.close()

# 4. Monthly sales trend
print("\n4. MONTHLY SALES TREND")

monthly_sales = (
    successful_sales
    .set_index("transaction_date")
    .resample("ME")["premium_amount_inr"]
    .sum()
)

print(monthly_sales.tail(12))

plt.figure(figsize=(12, 5))

monthly_sales.plot()

plt.title("Monthly Successful Premium Trend")
plt.xlabel("Month")
plt.ylabel("Premium Amount (INR)")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "monthly_sales_trend.png"
)
plt.close()

# 5. Transaction status analysis
print("\n5. TRANSACTION STATUS ANALYSIS")

status_analysis = sales[
    "transaction_status"
].value_counts()

print(status_analysis)

plt.figure(figsize=(8, 5))

status_analysis.plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.title("Transaction Status Distribution")
plt.ylabel("")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "transaction_status.png"
)
plt.close()

# 6. Customer income analysis
print("\n6. CUSTOMER INCOME ANALYSIS")

print(customers["annual_income_inr"].describe())

plt.figure(figsize=(9, 5))

plt.hist(
    customers["annual_income_inr"],
    bins=40
)

plt.title("Customer Annual Income Distribution")
plt.xlabel("Annual Income (INR)")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "customer_income_distribution.png"
)
plt.close()

# 7. Final summary
print("\n========== EDA COMPLETED ==========")

print("All analysis completed successfully.")

print("\nCharts saved inside:")
print(REPORT_DIR)

print("\nReports saved inside:")
print(BASE_DIR / "reports")
