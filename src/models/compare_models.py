import mlflow
import pandas as pd

from pathlib import Path

OUTPUT_PATH = Path("reports/model_comparison.csv")


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    experiment = mlflow.get_experiment_by_name(
        "GridPulse-Forecasting"
    )

    if experiment is None:
        raise ValueError("MLflow experiment not found.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"]
    )

    run_names = {
        "RandomForest-Baseline": "Random Forest",
        "Persistence-Baseline": "Persistence Baseline"
    }

    results = {}

    for run_name, display_name in run_names.items():
        matching_runs = runs[
            runs["tags.mlflow.runName"] == run_name
        ]

        if matching_runs.empty:
            raise ValueError(f"No MLflow run found: {run_name}")

        latest_run = matching_runs.iloc[0]

        results[display_name] = {
            "mae": latest_run["metrics.mae"],
            "rmse": latest_run["metrics.rmse"],
            "r2": latest_run["metrics.r2"]
        }

    comparison = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH)

    print("\nDynamic Model Comparison:")
    print(comparison)
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()