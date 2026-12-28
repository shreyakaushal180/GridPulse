import pandas as pd
from pathlib import Path

INPUT_PATH = Path("data/processed/cleaned_data.csv")
OUTPUT_PATH = Path("data/processed/features.csv")


def create_features(df):
    df = df.copy()

    # Time-based features
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.day_of_week
    df["month"] = df.index.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Identify continuous one-minute sequences
    time_diff = df.index.to_series().diff()
    segment_id = time_diff.ne(pd.Timedelta(minutes=1)).cumsum()

    # Calculate lag features within each continuous sequence
    grouped = df.groupby(segment_id)["Global_active_power"]

    df["lag_1"] = grouped.shift(1)
    df["lag_60"] = grouped.shift(60)
    df["lag_1440"] = grouped.shift(1440)

    # Rolling mean using only previous observations
    df["rolling_mean_60"] = grouped.transform(
        lambda s: s.shift(1).rolling(window=60).mean()
    )

    # Remove rows without sufficient historical observations
    df = df.dropna()

    return df


def main():
    df = pd.read_csv(
        INPUT_PATH,
        index_col="datetime",
        parse_dates=True
    )

    df = create_features(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH)

    print("Feature engineering completed!")
    print("Final shape:", df.shape)
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()