
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient


# Mock model loading for automated tests.
mock_model = MagicMock()
mock_model.predict.return_value = [1.2055]

with patch("joblib.load", return_value=mock_model):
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
    assert response.json()["predicted_global_active_power_kw"] == 1.2055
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

