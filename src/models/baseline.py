import pandas as pd
import numpy as np
import yaml
import mlflow

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = Path("data/processed/features.csv")
CONFIG_PATH = Path("configs/model_config.yaml")


def main():
    with open(CONFIG_PATH, "r") as file:
        config = yaml.safe_load(file)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("GridPulse-Forecasting")

    df = pd.read_csv(
        DATA_PATH,
        index_col="datetime",
        parse_dates=True
    ).sort_index()

    target = config["data"]["target_column"]

    split_index = int(
        len(df) * (1 - config["data"]["test_size"])
    )

    test_data = df.iloc[split_index:]

    # Predict current consumption using previous minute's consumption
    y_true = test_data[target]
    predictions = test_data["lag_1"]

    metrics = {
        "mae": mean_absolute_error(y_true, predictions),
        "rmse": np.sqrt(mean_squared_error(y_true, predictions)),
        "r2": r2_score(y_true, predictions)
    }

    with mlflow.start_run(run_name="Persistence-Baseline"):
        mlflow.log_metrics(metrics)
        print("\nMLflow Run ID:", mlflow.active_run().info.run_id)

    print("\nPersistence Baseline Evaluation:")

    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.4f}")


if __name__ == "__main__":
    main()