    ROUND(SUM(commission_amount_inr), 2) AS total_commission_inr,
    ROUND(AVG(commission_amount_inr), 2) AS average_commission_inr
FROM sales_transactions
WHERE LOWER(transaction_status) = 'successful';

-- 5. Customer-level purchase summary
SELECT
    c.customer_id,
    c.city,
    c.primary_policy_type,
    COUNT(t.transaction_id) FILTER (
        WHERE LOWER(t.transaction_status) = 'successful'
    ) AS successful_purchase_count,
    ROUND(COALESCE(SUM(t.commission_amount_inr) FILTER (
        WHERE LOWER(t.transaction_status) = 'successful'
    ), 0), 2) AS total_commission_inr
FROM customer_profiles c
LEFT JOIN sales_transactions t ON t.customer_id = c.customer_id
GROUP BY c.customer_id, c.city, c.primary_policy_type
ORDER BY total_commission_inr DESC;

-- 6. Revenue/commission by policy type
SELECT
    policy_type,
    COUNT(*) AS successful_transactions,
    ROUND(SUM(premium_amount_inr), 2) AS total_premium_inr,
    ROUND(SUM(commission_amount_inr), 2) AS total_commission_inr
FROM sales_transactions
WHERE LOWER(transaction_status) = 'successful'
GROUP BY policy_type
ORDER BY total_commission_inr DESC;

-- 7. RFM analysis
-- Reference date matches the project analysis: 29-Nov-2026.
-- Recency = days since most recent successful transaction.
-- Frequency = number of successful transactions.
-- Monetary = total commission from successful transactions.
WITH successful_sales AS (
    SELECT customer_id, transaction_date, commission_amount_inr
    FROM sales_transactions
    WHERE LOWER(transaction_status) = 'successful'
),
rfm AS (
    SELECT
        c.customer_id,
        COALESCE((DATE '2026-11-29' - MAX(s.transaction_date)),
                 (DATE '2026-11-29' - c.signup_date)) AS recency_days,
        COUNT(s.transaction_date) AS frequency,
        COALESCE(SUM(s.commission_amount_inr), 0) AS monetary_inr
    FROM customer_profiles c
    LEFT JOIN successful_sales s ON s.customer_id = c.customer_id
    GROUP BY c.customer_id, c.signup_date
)
SELECT
    customer_id,
    recency_days,
    frequency,
    ROUND(monetary_inr, 2) AS monetary_inr,
    NTILE(5) OVER (ORDER BY recency_days DESC) AS recency_score,
    NTILE(5) OVER (ORDER BY frequency ASC) AS frequency_score,
    NTILE(5) OVER (ORDER BY monetary_inr ASC) AS monetary_score
FROM rfm
ORDER BY monetary_inr DESC;

-- 8. Customer segmentation summary using simple business rules
WITH customer_value AS (
    SELECT
        c.customer_id,
        COALESCE(MAX(t.transaction_date), c.signup_date) AS last_activity_date,
        COUNT(t.transaction_id) FILTER (
            WHERE LOWER(t.transaction_status) = 'successful'
        ) AS frequency,
        COALESCE(SUM(t.commission_amount_inr) FILTER (
            WHERE LOWER(t.transaction_status) = 'successful'
        ), 0) AS monetary_inr
    FROM customer_profiles c
    LEFT JOIN sales_transactions t ON t.customer_id = c.customer_id
    GROUP BY c.customer_id, c.signup_date
),
segments AS (
    SELECT *,
        CASE
            WHEN frequency = 0 THEN 'No Successful Purchase'
            WHEN monetary_inr >= 50000 AND frequency >= 3 THEN 'High Value Customers'
            WHEN last_activity_date >= DATE '2026-11-29' - INTERVAL '90 days'
                THEN 'Recent Active Customers'
            WHEN last_activity_date < DATE '2026-11-29' - INTERVAL '365 days'
                THEN 'At Risk Customers'
            ELSE 'Potential Customers'
        END AS segment_name
    FROM customer_value
)
SELECT
    segment_name,
    COUNT(*) AS customer_count,
    ROUND(AVG(frequency), 2) AS average_frequency,
    ROUND(AVG(monetary_inr), 2) AS average_commission_inr
FROM segments
GROUP BY segment_name
ORDER BY customer_count DESC;

-- 9. Monthly commission trend
SELECT
    DATE_TRUNC('month', transaction_date)::DATE AS transaction_month,
    COUNT(*) AS successful_transactions,
    ROUND(SUM(commission_amount_inr), 2) AS commission_inr
FROM sales_transactions
WHERE LOWER(transaction_status) = 'successful'
GROUP BY DATE_TRUNC('month', transaction_date)
ORDER BY transaction_month;

-- 10. Acquisition channel performance
SELECT
    c.acquisition_channel,
    COUNT(DISTINCT c.customer_id) AS total_customers,
    COUNT(t.transaction_id) FILTER (
        WHERE LOWER(t.transaction_status) = 'successful'
    ) AS successful_transactions,
    ROUND(COALESCE(SUM(t.commission_amount_inr) FILTER (
        WHERE LOWER(t.transaction_status) = 'successful'
    ), 0), 2) AS commission_inr
FROM customer_profiles c
LEFT JOIN sales_transactions t ON t.customer_id = c.customer_id
GROUP BY c.acquisition_channel
ORDER BY commission_inr DESC;

-- End of analysis script.