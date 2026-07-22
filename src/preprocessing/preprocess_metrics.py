import pandas as pd
import glob
import os

# Read all CSV files
files = glob.glob("datasets/raw/*.csv")

df = pd.concat([pd.read_csv(file) for file in files])

# Convert CPU
df["CPU_m"] = df["CPU"].str.replace("m", "").astype(int)

# Convert Memory
df["Memory_Mi"] = df["Memory"].str.replace("Mi", "").astype(int)

# Convert timestamp
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# Remove old columns
df = df.drop(columns=["CPU", "Memory"])

# Save
os.makedirs("datasets/processed", exist_ok=True)

df.to_csv(
    "datasets/processed/processed_metrics.csv",
    index=False
)

print(df.head())
