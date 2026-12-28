import json
from pathlib import Path
import pandas as pd

METRICS_PATH = Path("reports/metrics.json")
OUTPUT_PATH = Path("reports/model_comparison.csv")


def main():
    with open(METRICS_PATH, "r") as file:
        rf_metrics = json.load(file)

    baseline_metrics = {
        "mae": 0.0719,
        "rmse": 0.2217,
        "r2": 0.9389
    }

    comparison = pd.DataFrame({
        "Persistence Baseline": baseline_metrics,
        "Random Forest": rf_metrics
    })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH)

    print("\nModel Comparison:")
    print(comparison)
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()