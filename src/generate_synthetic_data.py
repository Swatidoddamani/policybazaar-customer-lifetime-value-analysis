
import pandas as pd
import numpy as np
from pathlib import Path

# Reproducible synthetic data
rng = np.random.default_rng(42)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Dataset configuration
N_CUSTOMERS = 50000
TODAY = pd.Timestamp("2026-11-28")

print("Generating insurance customer profiles...")

# -------------------------------
# DATASET 1: CUSTOMER PROFILES
# -------------------------------

customer_ids = [
    f"PB{str(i).zfill(6)}"
    for i in range(1, N_CUSTOMERS + 1)
]

cities = [
    "Bengaluru", "Mumbai", "Delhi", "Gurugram",
    "Hyderabad", "Pune", "Chennai", "Kolkata",
    "Jaipur", "Ahmedabad"
]

policy_types = ["Health", "Motor", "Life", "Travel", "Home"]

channels = [
    "Website", "Mobile App", "Agent",
    "Partner", "Call Centre"
]

occupations = [
    "Salaried", "Self-employed",
    "Business", "Student", "Retired"
]

signup_dates = (
    pd.Timestamp("2021-01-01")
    + pd.to_timedelta(
        rng.integers(
            0, (TODAY - pd.Timestamp("2021-01-01")).days + 1,
            N_CUSTOMERS
        ),
        unit="D"
    )
)

profiles = pd.DataFrame({
    "customer_id": customer_ids,
    "age": rng.integers(18, 76, N_CUSTOMERS),
    "gender": rng.choice(
        ["Female", "Male", "Other"],
        N_CUSTOMERS,
        p=[0.43, 0.55, 0.02]
    ),
    "city": rng.choice(cities, N_CUSTOMERS),
    "annual_income_inr": rng.lognormal(
        mean=np.log(650000),
        sigma=0.55,
        size=N_CUSTOMERS
    ).round(0).astype(int),
    "occupation": rng.choice(occupations, N_CUSTOMERS),
    "primary_policy_type": rng.choice(policy_types, N_CUSTOMERS),
    "acquisition_channel": rng.choice(channels, N_CUSTOMERS),
    "signup_date": signup_dates
})

profiles.to_csv(
    RAW_DIR / "da_customer_profiles_synthetic.csv",
    index=False
)

print("Customer profiles generated:", len(profiles))


# -------------------------------
# DATASET 2: SALES TRANSACTIONS
# -------------------------------

print("Generating insurance sales transactions...")

# Every customer gets at least one transaction
transaction_counts = rng.poisson(
    lam=2.2,
    size=N_CUSTOMERS
) + 1

customer_index = np.repeat(
    np.arange(N_CUSTOMERS),
    transaction_counts
)

n_transactions = len(customer_index)

# Each transaction date must be after customer signup
signup_array = signup_dates.values.astype("datetime64[D]")
customer_signup = signup_array[customer_index]

days_available = (
    np.datetime64(TODAY.date(), "D") - customer_signup
).astype(int)

random_offsets = np.array([
    rng.integers(0, days + 1)
    for days in days_available
])

transaction_dates = (
    customer_signup
    + random_offsets.astype("timedelta64[D]")
)

transaction_policy = rng.choice(
    policy_types,
    n_transactions,
    p=[0.34, 0.28, 0.20, 0.10, 0.08]
)

premium_base = {
    "Health": 14500,
    "Motor": 8200,
    "Life": 18000,
    "Travel": 2800,
    "Home": 6500
}

base_amounts = np.array([
    premium_base[p] for p in transaction_policy
])

premium_amounts = np.maximum(
    500,
    rng.lognormal(
        mean=np.log(base_amounts),
        sigma=0.45
    )
).round(2)

transaction_status = rng.choice(
    ["Successful", "Pending", "Cancelled", "Refunded"],
    n_transactions,
    p=[0.91, 0.035, 0.035, 0.02]
)

commission_rates = rng.uniform(
    0.04, 0.16, n_transactions
)

commission_amounts = np.where(
    transaction_status == "Successful",
    premium_amounts * commission_rates,
    0
).round(2)

sales = pd.DataFrame({
    "transaction_id": [
        f"TX{str(i).zfill(8)}"
        for i in range(1, n_transactions + 1)
    ],
    "customer_id": np.array(customer_ids)[customer_index],
    "transaction_date": pd.to_datetime(transaction_dates),
    "policy_id": [
        f"POL{rng.integers(100000, 999999)}"
        for _ in range(n_transactions)
    ],
    "policy_type": transaction_policy,
    "transaction_type": rng.choice(
        ["New Purchase", "Renewal", "Upgrade", "Cross-sell"],
        n_transactions,
        p=[0.42, 0.38, 0.12, 0.08]
    ),
    "premium_amount_inr": premium_amounts,
    "commission_amount_inr": commission_amounts,
    "payment_method": rng.choice(
        ["UPI", "Credit Card", "Debit Card",
         "Net Banking", "Wallet"],
        n_transactions
    ),
    "transaction_status": transaction_status
})

sales.to_csv(
    RAW_DIR / "da_sales_transactions_synthetic.csv",
    index=False
)

print("Sales transactions generated:", len(sales))

# -------------------------------
# FINAL VERIFICATION
# -------------------------------

print("\n========== DATA GENERATION COMPLETE ==========")

print("\nCustomer Dataset:")
print(profiles.shape)
print(profiles.head())

print("\nSales Dataset:")
print(sales.shape)
print(sales.head())

print("\nUnique customers in sales:")
print(sales["customer_id"].nunique())

print("\nSuccessful transactions:")
print(
    (sales["transaction_status"] == "Successful").sum()
)

print("\nFiles saved inside:", RAW_DIR)
print("\nBoth datasets are SYNTHETIC practice data.")
