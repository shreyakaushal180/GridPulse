<div align="center">

#  GridPulse

### Household electricity forecasting, from raw data to a monitored API

[![CI](https://github.com/shreyakaushal180/GridPulse/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/shreyakaushal180/GridPulse/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-13ADC7?logo=dvc&logoColor=white)

[Problem](#-problem-statement) • [Results](#-results) • [Architecture](#%EF%B8%8F-how-it-works) • [Quick Start](#-quick-start) • [API](#-api-reference) • [Monitoring](#-monitoring)

</div>

---

##  Problem Statement

Household electricity demand changes constantly with the time of day, the day of the week, the season and the habits of the people at home. Without a forecast, high consumption is usually noticed only after it has happened.

A model in a notebook does not solve this on its own. To be useful, a forecast must be reproducible, available to other applications and observable once deployed.

> [!NOTE]
> **GridPulse addresses both needs.**
> It predicts a household's `Global_active_power` (kW) from calendar features and recent consumption history, and wraps the model in an MLOps workflow covering versioning, experiment tracking, testing, deployment and monitoring.

##  Results

<div align="center">

|  MAE |  RMSE |  R² |
|:---:|:---:|:---:|
| **0.0817 kW** | **0.2188 kW** | **0.9405** |

<sub>Random Forest regressor · chronological 80/20 train-test split</sub>

</div>

| | What you get |
|---|---|
|  **Reproducible** | DVC versions data and model, MLflow tracks experiments |
|  **Deployable** | FastAPI service running with Docker Compose |
|  **Observable** | Prometheus collects API metrics for Grafana |
|  **Tested** | Pytest runs in GitHub Actions |

##  How It Works

```mermaid
flowchart LR
    subgraph Data
        A[Raw data] --> B[Preprocessing] --> C[Features]
    end
    subgraph Model
        D[Training] --> E[Model artifact]
        D --> F[MLflow]
    end
    subgraph Serving
        G[FastAPI] --> H[Prometheus] --> I[Grafana]
    end
    C --> D
    E --> G
    classDef data fill:#dbeafe,stroke:#2563eb,color:#111
    classDef model fill:#fef3c7,stroke:#d97706,color:#111
    classDef serve fill:#dcfce7,stroke:#16a34a,color:#111
    class A,B,C data
    class D,E,F model
    class G,H,I serve
```

### Model Inputs

| Feature | Description |
|---|---|
| `hour`, `day_of_week`, `month` | Calendar position of the prediction |
| `is_weekend` | Weekend indicator (0 or 1) |
| `lag_1`, `lag_60`, `lag_1440` | Consumption 1, 60 and 1440 observations earlier |
| `rolling_mean_60` | Rolling average over 60 observations |

##  Quick Start

### Prerequisites

- Python 3.13
- Git
- Docker with Docker Compose (for the full stack)
- Access to the project's DVC remote

### Installation

```bash
git clone https://github.com/shreyakaushal180/GridPulse.git
cd GridPulse
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the dependencies and fetch the data and model:

```bash
python -m pip install --upgrade pip
pip install -r requirements-ci.txt
dvc pull
```

### Run the API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Interactive documentation is available at http://localhost:8000/docs.

## 🔌 API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | Health check |
| POST | `/predict` | Predict active power |
| GET | `/docs` | Interactive documentation |
| GET | `/metrics` | Prometheus metrics |

### Example Request

For macOS, Linux or Git Bash:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"hour":18,"day_of_week":2,"month":6,"is_weekend":0,"lag_1":1.2,"lag_60":1.1,"lag_1440":0.9,"rolling_mean_60":1.15}'
```

For Windows PowerShell:

```powershell
$body = @{
  hour = 18; day_of_week = 2; month = 6; is_weekend = 0
  lag_1 = 1.2; lag_60 = 1.1; lag_1440 = 0.9; rolling_mean_60 = 1.15
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://localhost:8000/predict" -ContentType "application/json" -Body $body
```

Example response:

```json
{
  "predicted_global_active_power_kw": 1.2055,
  "unit": "kW"
}
```

##  Run the Full Stack

Add your Grafana environment variables to a local `.env` file, then run:

```bash
docker compose up --build -d
```

| Service | URL |
|---|---|
| GridPulse API | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

Stop the services with `docker compose down`.

##  Training Pipeline

Run these from the repository root:

```bash
python src/data/preprocess_data.py
python src/data/feature_engineering.py
python src/models/train.py
```

The training script reads `data/processed/features.csv`, trains a `RandomForestRegressor`, and saves:

- the model to `models/random_forest.joblib`
- the metrics to `reports/metrics.json`
- the parameters, metrics and model to MLflow (`mlflow.db`)

To browse experiments, start the MLflow UI and open http://localhost:5000:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Use `dvc status` to check whether DVC-managed files or pipeline stages have changed.

##  Monitoring

Prometheus scrapes `/metrics` every 15 seconds, and Grafana can use it as a data source for dashboards. The API exposes:

- total requests
- requests by method, endpoint and status
- request latency

##  Testing

```bash
python -m pytest -v
```

Tests cover the health and prediction endpoints, input validation and feature engineering. GitHub Actions runs them on pushes and pull requests targeting `master`.

##  Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.13 |
| Machine learning | Scikit-learn |
| Experiment tracking | MLflow, SQLite |
| Data and model versioning | DVC |
| API | FastAPI, Uvicorn, Pydantic |
| Testing and CI | Pytest, GitHub Actions |
| Deployment | Docker, Docker Compose |
| Monitoring | Prometheus, Grafana |

##  Project Structure

<details>
<summary><b>Click to expand</b></summary>

```text
GridPulse/
├── .github/workflows/ci.yml   # CI test workflow
├── configs/model_config.yaml  # Features and model settings
├── data/
│   ├── raw/                   # Versioned source data
│   └── processed/             # Cleaned data and engineered features
├── models/                    # Trained model artifact
├── reports/                   # Evaluation metrics
├── src/
│   ├── api/main.py            # FastAPI application
│   ├── data/                  # Processing and feature scripts
│   └── models/                # Training and comparison scripts
├── tests/                     # API and feature tests
├── Dockerfile
├── docker-compose.yml
├── prometheus.yml
└── requirements-*.txt
```

</details>

---

<div align="center">

 **Star this repo if you find it useful!**

[View on GitHub](https://github.com/shreyakaushal180/GridPulse)

</div>