
import pandas as pd
from pathlib import Path

# File paths
RAW_PATH = Path("data/raw/household_power_consumption.txt")
OUTPUT_PATH = Path("data/processed/cleaned_data.csv")

# 1. Load raw data
df = pd.read_csv(
    RAW_PATH,
    sep=";",
    na_values=["?"],
    low_memory=False
)

print("Raw dataset shape:", df.shape)

# 2. Combine date and time
df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True
)

df = df.drop(columns=["Date", "Time"])
df = df.set_index("datetime").sort_index()

# 3. Identify measurement columns
measurement_columns = df.columns.tolist()

# 4. Interpolate only missing runs of 5 minutes or fewer
for col in measurement_columns:
    missing = df[col].isna()

    groups = missing.ne(missing.shift()).cumsum()
    run_lengths = missing.groupby(groups).transform("sum")

    short_gap_mask = missing & (run_lengths <= 5)

    interpolated = df[col].interpolate(
        method="time",
        limit_area="inside"
    )

    df.loc[short_gap_mask, col] = interpolated.loc[short_gap_mask]

# 5. Remove remaining missing observations
df = df.dropna()

# 6. Save processed dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH)

# 7. Report results
print("\nPreprocessing completed!")
print("Final shape:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())
print("Date range:", df.index.min(), "to", df.index.max())
print("Saved to:", OUTPUT_PATH)
