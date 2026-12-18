
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/telco_customer_churn_cleaned.csv")

# 1. Create tenure groups
def tenure_group(tenure):
    if tenure <= 12:
        return "New Customers"
    elif tenure <= 36:
        return "Medium-Term Customers"
    else:
        return "Long-Term Customers"

df["TenureGroup"] = df["tenure"].apply(tenure_group)

# 2. Create monthly charge groups
def charge_group(charge):
    if charge < 40:
        return "Low Charges"
    elif charge < 80:
        return "Medium Charges"
    else:
        return "High Charges"

df["ChargeGroup"] = df["MonthlyCharges"].apply(charge_group)

# 3. Customer segmentation summary
print("\n--- TENURE GROUP ANALYSIS ---")
print(df.groupby("TenureGroup", observed=True).agg(
    Total_Customers=("customerID", "count"),
    Churned_Customers=("Churn", lambda x: (x == "Yes").sum())
))

# 4. Churn percentage by tenure group
print("\n--- CHURN RATE BY TENURE GROUP ---")
print(
    df.groupby("TenureGroup", observed=True)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .round(2)
)

# 5. Churn percentage by monthly charges
print("\n--- CHURN RATE BY CHARGE GROUP ---")
print(
    df.groupby("ChargeGroup", observed=True)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .round(2)
)

# 6. Churn by contract type
print("\n--- CHURN RATE BY CONTRACT ---")
print(
    df.groupby("Contract", observed=True)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .round(2)
)

# 7. Save segmented dataset
df.to_csv("dataset/customer_segments.csv", index=False)

print("\nCUSTOMER SEGMENTATION COMPLETED!")
