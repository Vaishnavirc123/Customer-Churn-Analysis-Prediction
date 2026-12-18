
import pandas as pd
import sqlite3

# Load cleaned customer dataset
df = pd.read_csv("dataset/telco_customer_churn_cleaned.csv")

# Create SQLite database
connection = sqlite3.connect("customer_churn.db")

# Store dataset as SQL table
df.to_sql("customers", connection, if_exists="replace", index=False)

print("DATABASE AND TABLE CREATED SUCCESSFULLY!")

# QUERY 1: Total customers
query1 = """
SELECT COUNT(*) AS Total_Customers
FROM customers;
"""

# QUERY 2: Total churned customers
query2 = """
SELECT COUNT(*) AS Churned_Customers
FROM customers
WHERE Churn = 'Yes';
"""

# QUERY 3: Churn rate by contract
query3 = """
SELECT
    Contract,
    COUNT(*) AS Total_Customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS Churned_Customers,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        / COUNT(*), 2
    ) AS Churn_Rate
FROM customers
GROUP BY Contract
ORDER BY Churn_Rate DESC;
"""

# QUERY 4: Churn by payment method
query4 = """
SELECT
    PaymentMethod,
    COUNT(*) AS Total_Customers,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        / COUNT(*), 2
    ) AS Churn_Rate
FROM customers
GROUP BY PaymentMethod
ORDER BY Churn_Rate DESC;
"""

# QUERY 5: Average monthly charges by churn
query5 = """
SELECT
    Churn,
    ROUND(AVG(MonthlyCharges), 2) AS Average_Monthly_Charges
FROM customers
GROUP BY Churn;
"""

# QUERY 6: Churn by internet service
query6 = """
SELECT
    InternetService,
    COUNT(*) AS Total_Customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS Churned_Customers
FROM customers
GROUP BY InternetService;
"""

# Execute and display queries
queries = [
    ("TOTAL CUSTOMERS", query1),
    ("TOTAL CHURNED CUSTOMERS", query2),
    ("CHURN BY CONTRACT", query3),
    ("CHURN BY PAYMENT METHOD", query4),
    ("AVERAGE MONTHLY CHARGES", query5),
    ("CHURN BY INTERNET SERVICE", query6)
]

for title, query in queries:
    print("\n---", title, "---")
    result = pd.read_sql_query(query, connection)
    print(result)

connection.close()

print("\nSQL BUSINESS ANALYSIS COMPLETED SUCCESSFULLY!")
