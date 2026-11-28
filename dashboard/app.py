from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="PolicyBazaar Customer Analytics",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

CUSTOMER_FILE = BASE_DIR / "data" / "processed" / "cleaned_customer_profiles.csv"
SEGMENT_FILE = BASE_DIR / "reports" / "customer_segments.csv"
CLV_FILE = BASE_DIR / "reports" / "clv_predictions.csv"


# ---------------------------------
# LOAD DATA
# ---------------------------------

@st.cache_data
def load_data():
    customers = pd.read_csv(CUSTOMER_FILE)
    segments = pd.read_csv(SEGMENT_FILE)
    clv = pd.read_csv(CLV_FILE)

    # Keep one row per customer in the customer profile data
    customers = customers.drop_duplicates(subset="customer_id")

    # Predictions already contain the customer segment
    data = clv.merge(
        customers,
        on="customer_id",
        how="left",
        suffixes=("", "_profile")
    )

    return data, segments


try:
    data, segments = load_data()

except FileNotFoundError as error:
    st.error(f"Required project file was not found: {error}")
    st.info(
        "Please check that the customer, segment and CLV CSV files "
        "are saved in the correct project folders."
    )
    st.stop()

except Exception as error:
    st.error(f"Unable to load the project data: {error}")
    st.stop()


# ---------------------------------
# CHECK REQUIRED COLUMNS
# ---------------------------------

required_columns = [
    "customer_id",
    "Segment_Name",
    "Predicted_12M_CLV_INR"
]

missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()

data["Predicted_12M_CLV_INR"] = pd.to_numeric(
    data["Predicted_12M_CLV_INR"],
    errors="coerce"
).fillna(0)

if "Future_12M_Commission" in data.columns:
    data["Future_12M_Commission"] = pd.to_numeric(
        data["Future_12M_Commission"],
        errors="coerce"
    ).fillna(0)


# ---------------------------------
# DASHBOARD TITLE
# ---------------------------------

st.title("📊 PolicyBazaar Customer Analytics Dashboard")

st.markdown(
    "### Customer Segmentation and 12-Month Lifetime Value Prediction"
)

st.caption(
    "Analytics portfolio project using synthetic customer and transaction data."
)

st.divider()


# ---------------------------------
# SIDEBAR FILTERS
# ---------------------------------

st.sidebar.header("Dashboard Filters")

filtered_data = data.copy()


def add_filter(column, label):
    global filtered_data

    if column in filtered_data.columns:
        values = sorted(
            filtered_data[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected = st.sidebar.multiselect(
            label,
            options=values,
            default=values
        )

        filtered_data = filtered_data[
            filtered_data[column].astype(str).isin(selected)
        ]


add_filter("Segment_Name", "Customer Segment")
add_filter("city", "City")
add_filter("gender", "Gender")
add_filter("primary_policy_type", "Primary Policy Type")


if st.sidebar.button("Reset filters"):
    st.rerun()


# ---------------------------------
# KPI CARDS
# ---------------------------------

total_customers = filtered_data["customer_id"].nunique()

average_clv = filtered_data["Predicted_12M_CLV_INR"].mean()

total_predicted_clv = filtered_data[
    "Predicted_12M_CLV_INR"
].sum()

if "Future_12M_Commission" in filtered_data.columns:
    actual_commission = filtered_data[
        "Future_12M_Commission"
    ].sum()
else:
    actual_commission = 0


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

col2.metric(
    "Average Predicted CLV",
    f"₹{average_clv:,.2f}"
)

col3.metric(
    "Total Predicted CLV",
    f"₹{total_predicted_clv:,.2f}"
)

col4.metric(
    "Actual Future Commission",
    f"₹{actual_commission:,.2f}"
)


st.divider()


# ---------------------------------
# CUSTOMER SEGMENT ANALYSIS
# ---------------------------------

st.subheader("1. Customer Segment Analysis")

if not filtered_data.empty:

    segment_summary = (
        filtered_data.groupby("Segment_Name")
        .agg(
            Customer_Count=("customer_id", "nunique"),
            Average_Predicted_CLV=("Predicted_12M_CLV_INR", "mean")
        )
        .reset_index()
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            segment_summary,
            x="Segment_Name",
            y="Customer_Count",
            color="Segment_Name",
            title="Customer Count by Segment",
            labels={
                "Segment_Name": "Customer Segment",
                "Customer_Count": "Number of Customers"
            }
        )

        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            segment_summary,
            x="Segment_Name",
            y="Average_Predicted_CLV",
            color="Segment_Name",
            title="Average Predicted CLV by Segment",
            labels={
                "Segment_Name": "Customer Segment",
                "Average_Predicted_CLV": "Average CLV (₹)"
            }
        )

        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

else:
    st.warning("No customers match the selected filters.")


st.divider()


# ---------------------------------
# CLV ANALYSIS
# ---------------------------------

st.subheader("2. Customer Lifetime Value Analysis")

if not filtered_data.empty:

    clv_by_segment = (
        filtered_data.groupby("Segment_Name")
        ["Predicted_12M_CLV_INR"]
        .mean()
        .reset_index()
    )

    fig = px.pie(
        clv_by_segment,
        names="Segment_Name",
        values="Predicted_12M_CLV_INR",
        title="Share of Average Predicted CLV by Segment",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)


st.divider()


# ---------------------------------
# CUSTOMER DETAILS TABLE
# ---------------------------------

st.subheader("3. Customer-Level CLV Predictions")

display_columns = [
    "customer_id",
    "Segment_Name",
    "Predicted_12M_CLV_INR",
    "Future_12M_Commission",
    "city",
    "gender",
    "primary_policy_type"
]

available_columns = [
    column for column in display_columns
    if column in filtered_data.columns
]

customer_table = filtered_data[available_columns].copy()

customer_table = customer_table.sort_values(
    by="Predicted_12M_CLV_INR",
    ascending=False
)

st.dataframe(
    customer_table,
    use_container_width=True,
    hide_index=True
)


# ---------------------------------
# DOWNLOAD FILTERED DATA
# ---------------------------------

csv_data = filtered_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Customer Data",
    data=csv_data,
    file_name="policybazaar_filtered_clv_predictions.csv",
    mime="text/csv"
)


# ---------------------------------
# MODEL PERFORMANCE
# ---------------------------------

st.divider()

st.subheader("4. CLV Model Performance")

st.write("Random Forest Mean Absolute Error (MAE): **₹1,152.39**")
st.write("Baseline Mean Absolute Error: **₹1,220.73**")
st.write("R² Score: **0.1755**")

st.caption(
    "The current model performs slightly better than the baseline. "
    "Its predictive accuracy requires further improvement."
)


# ---------------------------------
# PROJECT DATA NOTE
# ---------------------------------

st.divider()

st.info(
    "Data note: This dashboard uses synthetic data generated for "
    "a learning and portfolio project. It does not contain official "
    "PolicyBazaar customer records."
)

st.caption("PolicyBazaar Analytics | Customer Segmentation and CLV Prediction")