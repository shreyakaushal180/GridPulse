import pandas as pd

from src.data.feature_engineering import create_features


def test_feature_columns():
    dates = pd.date_range("2024-01-01", periods=1500, freq="min")

    df = pd.DataFrame(
        {"Global_active_power": range(1, 1501)},
        index=dates
    )

    result = create_features(df)

    expected = [
        "hour", "day_of_week", "month", "is_weekend",
        "lag_1", "lag_60", "lag_1440", "rolling_mean_60"
    ]

    for column in expected:
        assert column in result.columns


def test_lag_1():
    dates = pd.date_range("2024-01-01", periods=1500, freq="min")

    df = pd.DataFrame(
        {"Global_active_power": range(1, 1501)},
        index=dates
    )

    result = create_features(df)

    assert result["lag_1"].iloc[0] == 1440


def test_no_missing_values():
    dates = pd.date_range("2024-01-01", periods=1500, freq="min")

    df = pd.DataFrame(
        {"Global_active_power": range(1, 1501)},
        index=dates
    )

    result = create_features(df)

    assert result.isna().sum().sum() == 0

def test_lag_does_not_cross_time_gaps():
    dates1 = pd.date_range("2024-01-01", periods=1500, freq="min")
    dates2 = pd.date_range("2024-01-02 02:00", periods=1500, freq="min")

    dates = dates1.append(dates2)

    df = pd.DataFrame(
        {"Global_active_power": range(1, 3001)},
        index=dates
    )

    result = create_features(df)

    assert dates2[0] not in result.index