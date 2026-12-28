
from pathlib import Path

import joblib
import pandas as pd
import yaml

from fastapi import FastAPI
from pydantic import BaseModel, Field

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi import Request, Response
import time

# Prometheus metrics
REQUEST_COUNT = Counter(
    "gridpulse_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "gridpulse_request_latency_seconds",
    "API request processing time"
)


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "random_forest.joblib"
CONFIG_PATH = ROOT_DIR / "configs" / "model_config.yaml"


# Load configuration
with open(CONFIG_PATH, "r") as file:
    config = yaml.safe_load(file)

FEATURES = config["features"]


# Load trained model
model = joblib.load(MODEL_PATH)


app = FastAPI(
    title="GridPulse API",
    description="Electricity consumption forecasting service",
    version="1.0.0"
)

@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start_time = time.time()

    response = await call_next(request)

    duration = time.time() - start_time

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code
    ).inc()

    REQUEST_LATENCY.observe(duration)

    return response


# Input validation
class PredictionInput(BaseModel):
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)
    is_weekend: int = Field(ge=0, le=1)

    lag_1: float = Field(ge=0)
    lag_60: float = Field(ge=0)
    lag_1440: float = Field(ge=0)
    rolling_mean_60: float = Field(ge=0)


@app.get("/")
def home():
    return {
        "message": "Welcome to GridPulse API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "RandomForestRegressor"
    }

@app.get("/metrics")
def metrics():
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.post("/predict")
def predict(data: PredictionInput):
    input_data = pd.DataFrame(
        [data.model_dump()]
    )[FEATURES]

    prediction = model.predict(input_data)[0]

    return {
        "predicted_global_active_power_kw": round(float(prediction), 4),
        "unit": "kW"
    }
