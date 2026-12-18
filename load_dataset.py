
import pandas as pd

# Load original dataset
file_path = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(file_path)

print("--- BEFORE CLEANING ---")
print("TotalCharges data type:", df["TotalCharges"].dtype)

# Remove extra spaces
df["TotalCharges"] = df["TotalCharges"].str.strip()

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values after conversion
print("\n--- MISSING VALUES AFTER CONVERSION ---")
print(df.isnull().sum())

# Check customers with missing TotalCharges
print("\n--- CUSTOMERS WITH MISSING TOTAL CHARGES ---")
print(df[df["TotalCharges"].isnull()][["tenure", "TotalCharges"]])

# Fill missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Verify data types
print("\n--- AFTER CLEANING ---")
print(df.dtypes)

# Verify missing values
print("\n--- FINAL MISSING VALUES ---")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("dataset/telco_customer_churn_cleaned.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")
