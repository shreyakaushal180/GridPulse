
from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint():
    payload = {
        "hour": 18,
        "day_of_week": 2,
        "month": 6,
        "is_weekend": 0,
        "lag_1": 1.2,
        "lag_60": 1.1,
        "lag_1440": 0.9,
        "rolling_mean_60": 1.15
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert "predicted_global_active_power_kw" in response.json()
    assert response.json()["unit"] == "kW"


def test_prediction_rejects_invalid_hour():
    payload = {
        "hour": 25,
        "day_of_week": 2,
        "month": 6,
        "is_weekend": 0,
        "lag_1": 1.2,
        "lag_60": 1.1,
        "lag_1440": 0.9,
        "rolling_mean_60": 1.15
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
