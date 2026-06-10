WITH base AS (
    SELECT
        order_time,
        CASE
            WHEN order_source = 'In-Store' THEN 'in_store'
            WHEN order_source = 'App + Web' THEN 'delivery'
            ELSE 'other'
        END AS channel,
        store_id,
        store_name,
        district,
        store_city,
        app_user_id,
        customer_membership,
        qty,
        gross_sales
    FROM lakehouse_tch.main_tch.ds_fact_master_bill_detail_txn
    WHERE state = 'paid'
)
SELECT
    DATE_TRUNC('hour', order_time) AS order_hour,
    CAST(DATE(order_time) AS DATE) AS order_date,
    HOUR(order_time) AS hour,
    store_id,
    store_name,
    district,
    store_city,
    channel,
    SUM(qty) AS qty_sum,
    SUM(gross_sales) AS gross_sales_sum,
    COUNT(*) AS detail_line_count,
    COUNT(DISTINCT app_user_id) AS member_customer_count,
    SUM(CASE WHEN app_user_id IS NULL OR app_user_id = '' THEN 1 ELSE 0 END) AS guest_line_count
FROM base
WHERE channel IN ('in_store', 'delivery')
GROUP BY
    DATE_TRUNC('hour', order_time),
    CAST(DATE(order_time) AS DATE),
    HOUR(order_time),
    store_id,
    store_name,
    district,
    store_city,
    channel;

