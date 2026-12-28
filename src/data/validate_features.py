import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/features.csv")

df = pd.read_csv(
    DATA_PATH,
    index_col="datetime",
    parse_dates=True
)

print("Dataset shape:", df.shape)
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate timestamps:", df.index.duplicated().sum())

# Check time gaps
time_diff = df.index.to_series().diff()

print("\nTime intervals:")
print(time_diff.value_counts().head(10))

# Check lag feature availability
print("\nLag feature statistics:")
print(df[["lag_1", "lag_60", "lag_1440", "rolling_mean_60"]].describe())