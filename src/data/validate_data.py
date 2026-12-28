import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/cleaned_data.csv")

df = pd.read_csv(
    DATA_PATH,
    index_col="datetime",
    parse_dates=True
)

print("Dataset shape:", df.shape)
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate timestamps:", df.index.duplicated().sum())
print("Datetime sorted:", df.index.is_monotonic_increasing)
print("\nColumn names:", df.columns.tolist())

print("\nTarget statistics:")
print(df["Global_active_power"].describe())

print("\nLargest time gaps:")
print(df.index.to_series().diff().value_counts().head(10))