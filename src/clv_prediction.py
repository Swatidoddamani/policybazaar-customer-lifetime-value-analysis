
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CUSTOMER_FILE = DATA_DIR / "cleaned_customer_profiles.csv"
SALES_FILE = DATA_DIR / "cleaned_sales_transactions.csv"
SEGMENT_FILE = REPORT_DIR / "customer_segments.csv"

print("\n========== CLV PREDICTION MODEL ==========")

# ==========================================
# 2. LOAD DATASETS
# ==========================================

customers = pd.read_csv(CUSTOMER_FILE)
sales = pd.read_csv(SALES_FILE)
segments = pd.read_csv(SEGMENT_FILE)

print("Customers loaded:", customers.shape)
print("Sales loaded:", sales.shape)
print("Segments loaded:", segments.shape)

# ==========================================
# 3. DATA PREPARATION
# ==========================================

customers["signup_date"] = pd.to_datetime(
    customers["signup_date"],
    errors="coerce"
)

sales["transaction_date"] = pd.to_datetime(
    sales["transaction_date"],
    errors="coerce"
)

sales["premium_amount_inr"] = pd.to_numeric(
    sales["premium_amount_inr"],
    errors="coerce"
).fillna(0)

sales["commission_amount_inr"] = pd.to_numeric(
    sales["commission_amount_inr"],
    errors="coerce"
).fillna(0)

sales["transaction_status"] = (
    sales["transaction_status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

sales = sales.dropna(subset=["transaction_date"])

successful_sales = sales[
    sales["transaction_status"] == "successful"
].copy()

if successful_sales.empty:
    raise ValueError("No successful transactions found.")

# ==========================================
# 4. DEFINE HISTORICAL AND FUTURE PERIODS
# ==========================================

# Use the latest successful transaction date
# as the end of the observation period.

end_date = successful_sales["transaction_date"].max()

# Last 365 days are used as the target period.
cutoff_date = end_date - pd.Timedelta(days=365)

print("\nHistorical period ends:", cutoff_date.date())
print("Future target period ends:", end_date.date())

historical_sales = successful_sales[
    successful_sales["transaction_date"] <= cutoff_date
].copy()

future_sales = successful_sales[
    (successful_sales["transaction_date"] > cutoff_date)
    & (successful_sales["transaction_date"] <= end_date)
].copy()

print("Historical successful transactions:", len(historical_sales))
print("Future successful transactions:", len(future_sales))

# ==========================================
# 5. BUILD HISTORICAL CUSTOMER FEATURES
# ==========================================

historical_features = historical_sales.groupby(
    "customer_id"
).agg(
    Hist_Recency_Days=(
        "transaction_date",
        lambda x: (cutoff_date - x.max()).days
    ),
    Hist_Frequency=("transaction_id", "count"),
    Hist_Total_Premium=("premium_amount_inr", "sum"),
    Hist_Total_Commission=("commission_amount_inr", "sum"),
    Hist_Avg_Premium=("premium_amount_inr", "mean"),
    Hist_Unique_Policy_Types=("policy_type", "nunique")
).reset_index()

# ==========================================
# 6. CALCULATE FUTURE CLV TARGET
# ==========================================

future_clv = future_sales.groupby(
    "customer_id"
).agg(
    Future_12M_Commission=(
        "commission_amount_inr",
        "sum"
    )
).reset_index()

# ==========================================
# 7. PREPARE ELIGIBLE CUSTOMERS
# ==========================================

# Only customers who had signed up by the
# historical cutoff date are eligible.

model_data = customers[
    customers["signup_date"].notna()
    & (customers["signup_date"] <= cutoff_date)
].copy()

# Customer tenure at the historical cutoff
model_data["Customer_Tenure_Days"] = (
    cutoff_date - model_data["signup_date"]
).dt.days

# Merge historical features
model_data = model_data.merge(
    historical_features,
    on="customer_id",
    how="left"
)

# Merge future commission target
model_data = model_data.merge(
    future_clv,
    on="customer_id",
    how="left"
)

# Merge K-Means segment names
model_data = model_data.merge(
    segments[["customer_id", "Segment_Name"]].drop_duplicates(
        subset=["customer_id"]
    ),
    on="customer_id",
    how="left"
)

# Fill missing historical values for customers
# who had not purchased before the cutoff.

history_columns = [
    "Hist_Recency_Days",
    "Hist_Frequency",
    "Hist_Total_Premium",
    "Hist_Total_Commission",
    "Hist_Avg_Premium",
    "Hist_Unique_Policy_Types"
]

model_data[history_columns] = (
    model_data[history_columns].fillna(0)
)

# Customers without future successful purchases
# have zero future commission.

model_data["Future_12M_Commission"] = (
    model_data["Future_12M_Commission"].fillna(0)
)

print("\nEligible customers:", len(model_data))
print(
    "Customers with future commission:",
    (model_data["Future_12M_Commission"] > 0).sum()
)

if len(model_data) < 20:
    raise ValueError(
        "Not enough eligible customers to train the model."
    )

# ==========================================
# 8. SELECT MODEL FEATURES
# ==========================================

numeric_features = [
    "age",
    "annual_income_inr",
    "Customer_Tenure_Days",
    "Hist_Recency_Days",
    "Hist_Frequency",
    "Hist_Total_Premium",
    "Hist_Total_Commission",
    "Hist_Avg_Premium",
    "Hist_Unique_Policy_Types"
]

categorical_features = [
    "gender",
    "city",
    "occupation",
    "primary_policy_type",
    "acquisition_channel"
]

feature_columns = numeric_features + categorical_features

# Convert numeric features
for column in numeric_features:
    model_data[column] = pd.to_numeric(
        model_data[column],
        errors="coerce"
    )

X = model_data[feature_columns]
y = model_data["Future_12M_Commission"]

# ==========================================
# 9. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 10. PREPROCESSING
# ==========================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ==========================================
# 11. BUILD RANDOM FOREST MODEL
# ==========================================

clv_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=150,
                max_depth=14,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# ==========================================
# 12. TRAIN MODEL
# ==========================================

print("\nTraining Random Forest model...")

clv_model.fit(X_train, y_train)

print("Model training completed.")

# ==========================================
# 13. EVALUATE MODEL
# ==========================================

predictions = clv_model.predict(X_test)

predictions = np.maximum(predictions, 0)

mae = mean_absolute_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

# Baseline model for comparison
baseline = DummyRegressor(strategy="median")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

print("\n========== MODEL EVALUATION ==========")

print("Random Forest MAE: ₹", round(mae, 2))
print("Baseline MAE: ₹", round(baseline_mae, 2))
print("R2 Score:", round(r2, 4))

# ==========================================
# 14. PREDICT CLV FOR ELIGIBLE CUSTOMERS
# ==========================================

all_predictions = clv_model.predict(X)

model_data["Predicted_12M_CLV_INR"] = np.maximum(
    all_predictions,
    0
)

# ==========================================
# 15. SAVE PREDICTIONS
# ==========================================

prediction_file = REPORT_DIR / "clv_predictions.csv"

model_data.to_csv(
    prediction_file,
    index=False
)

# ==========================================
# 16. SAVE MODEL
# ==========================================

joblib.dump(
    clv_model,
    MODEL_DIR / "clv_model.joblib"
)

# ==========================================
# 17. SAVE EVALUATION METRICS
# ==========================================

metrics_file = REPORT_DIR / "clv_model_metrics.txt"

with open(metrics_file, "w", encoding="utf-8") as file:

    file.write("CLV MODEL EVALUATION\n")
    file.write("====================\n")
    file.write(f"Eligible customers: {len(model_data)}\n")
    file.write(f"Historical cutoff: {cutoff_date.date()}\n")
    file.write(f"Future period end: {end_date.date()}\n")
    file.write(f"Random Forest MAE: {mae:.2f}\n")
    file.write(f"Baseline MAE: {baseline_mae:.2f}\n")
    file.write(f"R2 Score: {r2:.4f}\n")

# ==========================================
# 18. DISPLAY RESULTS
# ==========================================

print("\n========== CLV SUMMARY ==========")

print(
    model_data[
        ["Future_12M_Commission", "Predicted_12M_CLV_INR"]
    ].describe().round(2)
)

print("\nSample CLV predictions:")

print(
    model_data[
        [
            "customer_id",
            "Segment_Name",
            "Future_12M_Commission",
            "Predicted_12M_CLV_INR"
        ]
    ].head(10).to_string(index=False)
)

print("\n========== SAVED FILES ==========")

print("Predictions:", prediction_file)
print("Model:", MODEL_DIR / "clv_model.joblib")
print("Metrics:", metrics_file)

print("\nCLV prediction completed successfully!")
