
import pandas as pd
import yaml
import joblib
import json
import numpy as np
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_PATH = Path("data/processed/features.csv")
CONFIG_PATH = Path("configs/model_config.yaml")
MODEL_PATH = Path("models/random_forest.joblib")
METRICS_PATH = Path("reports/metrics.json")


def load_config():
    with open(CONFIG_PATH, "r") as file:
        return yaml.safe_load(file)


def main():

    # 1. Configure MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("GridPulse-Forecasting")

    # 2. Load configuration
    config = load_config()

    # 3. Load dataset
    df = pd.read_csv(
        DATA_PATH,
        index_col="datetime",
        parse_dates=True
    ).sort_index()

    target = config["data"]["target_column"]
    features = config["features"]

    X = df[features]
    y = df[target]

    # 4. Chronological train-test split
    split_index = int(
        len(df) * (1 - config["data"]["test_size"])
    )

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    # 5. Initialize model
    model_config = config["model"].copy()
    model_config.pop("name")

    random_state = config["data"]["random_state"]

    model = RandomForestRegressor(
        **model_config,
        random_state=random_state
    )

    # 6. Start MLflow experiment run
    with mlflow.start_run(run_name="RandomForest-Baseline"):

        print("Training Random Forest...")

        # Train
        model.fit(X_train, y_train)

        # Predict
        predictions = model.predict(X_test)

        # Evaluate
        metrics = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(
                np.sqrt(mean_squared_error(y_test, predictions))
            ),
            "r2": float(r2_score(y_test, predictions))
        }

        # 7. Log parameters
        mlflow.log_params(model_config)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("test_size", config["data"]["test_size"])
        mlflow.log_param("features", ",".join(features))
        mlflow.log_param("training_samples", len(X_train))
        mlflow.log_param("testing_samples", len(X_test))

        # 8. Log metrics
        mlflow.log_metrics(metrics)

        # 9. Log trained model
        mlflow.sklearn.log_model(
        sk_model=model,
        name="random-forest",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
        )
        

        # 10. Save local model and metrics
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, MODEL_PATH)

        with open(METRICS_PATH, "w") as file:
            json.dump(metrics, file, indent=4)

        print("\nModel Evaluation:")
        for name, value in metrics.items():
            print(f"{name.upper()}: {value:.4f}")

        print("\nMLflow Run ID:", mlflow.active_run().info.run_id)

        print("\nModel saved to:", MODEL_PATH)
        print("Metrics saved to:", METRICS_PATH)


if __name__ == "__main__":
    main()

