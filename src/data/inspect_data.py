import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/household_power_consumption.txt")

df = pd.read_csv(
    DATA_PATH,
    sep=";",
    na_values=["?"],
    low_memory=False
)

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\n--- Missing Data Percentage ---")
print((df.isnull().mean() * 100).round(2))

print("\n--- Rows with Missing Measurements ---")
missing_rows = df[df.isnull().any(axis=1)]

print("Total:", len(missing_rows))

print("\nFirst missing observations:")
print(missing_rows[["Date", "Time"]].head(10))

print("\n--- Date Range ---")
print("Start:", df["Date"].iloc[0])
print("End:", df["Date"].iloc[-1])

# Convert Date and Time into datetime
df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True
)

# Identify missing rows
missing = df[df["Global_active_power"].isna()].copy()

# Calculate time gaps between missing observations
missing["time_diff"] = missing["datetime"].diff()

print("\n--- Missing Data Gap Analysis ---")
print(missing["time_diff"].value_counts().head(10))

# Find longest continuous missing period
missing["group"] = (
    missing["time_diff"] != pd.Timedelta(minutes=1)
).cumsum()

groups = missing.groupby("group").agg(
    start=("datetime", "min"),
    end=("datetime", "max"),
    duration=("datetime", "count")
)

print("\n--- Longest Missing Periods ---")
print(groups.sort_values("duration", ascending=False).head(10))